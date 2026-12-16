############################
# Sequential Reference Types
############################

abstract type AbstractSequentialRef end

"""
    SequentialProgramInputRef(input_index, name, type, node_key)

Reference to one original MAGE shared input. These references render as `x1`,
`x2`, ... because shared inputs are function arguments, not computed tmp values.
"""
struct SequentialProgramInputRef <: AbstractSequentialRef
    input_index::Int
    name::Symbol
    type::Type
    node_key::Tuple
end

"""
    SequentialTmpRef(tmp_index, tmp_name, type, node_key)

Reference to a previously emitted temporary value. These references render as
`tmp1`, `tmp2`, ... and always point back to the original node that produced
that tmp.
"""
struct SequentialTmpRef <: AbstractSequentialRef
    tmp_index::Int
    tmp_name::Symbol
    type::Type
    node_key::Tuple
end

############################
# Type Assertion Policy
############################

const SequentialReturnTypePolicy = Union{Type, NoTypeAssertion}

############################
# Sequential IR Types
############################

abstract type AbstractSequentialStep end

"""
    SequentialCallStep

One generated operation assignment of the shape
`tmpN = safe_call(fn, args...; return_type=policy)`.
"""
struct SequentialCallStep <: AbstractSequentialStep
    tmp_name::Symbol
    node_key::Tuple
    original_node::AbstractEvolvableNode
    fn::FunctionWrapper
    display_name::Symbol
    inputs::Vector{AbstractSequentialRef}
    return_type::Type
    return_type_policy::SequentialReturnTypePolicy
    # Explicit typed inner constructor avoids redundant `convert` checks on abstract fields.
    function SequentialCallStep(
            tmp_name::Symbol,
            node_key::Tuple,
            original_node::AbstractEvolvableNode,
            fn::FunctionWrapper,
            display_name::Symbol,
            inputs::Vector{AbstractSequentialRef},
            return_type::Type,
            return_type_policy::SequentialReturnTypePolicy,
        )
        return new(tmp_name, node_key, original_node, fn, display_name, inputs, return_type, return_type_policy)
    end
end

"""
    SequentialConstantStep

One generated constant assignment of the shape `tmpN = literal`.
"""
struct SequentialConstantStep <: AbstractSequentialStep
    tmp_name::Symbol
    node_key::Tuple
    original_node::ConstantNode
    value::Any
    return_type::Type
end

"""
    SequentialOutput

One generated output alias of the shape `outN = source`.
"""
struct SequentialOutput
    output_name::Symbol
    source::AbstractSequentialRef
    original_output_index::Int
    original_output_node::AbstractOutputNode
end

"""
    SequentialBuildState(model_architecture, assert_return_types)

Mutable state used while compiling. It is deliberately explicit so every
compiler decision can be inspected before finalizing a `SequentialProgram`.
"""
mutable struct SequentialBuildState
    model_architecture::modelArchitecture
    assert_return_types::Bool
    node_to_tmp::Dict{Tuple, Symbol}
    node_to_idx::IdDict{AbstractNode, Int}
    steps::Vector{AbstractSequentialStep}
    outputs::Vector{SequentialOutput}
    skipped_duplicates::Vector{Tuple{Tuple, Symbol}}
    operation_order::Vector{Tuple}
    notes::Vector{String}
end

function SequentialBuildState(
        model_architecture::modelArchitecture;
        assert_return_types::Bool = true,
    )
    return SequentialBuildState(
        model_architecture,
        assert_return_types,
        Dict{Tuple, Symbol}(),
        IdDict{AbstractNode, Int}(),
        AbstractSequentialStep[],
        SequentialOutput[],
        Vector{Tuple{Tuple, Symbol}}(),
        Tuple[],
        String[],
    )
end

"""
    SequentialProgram

Readable, inspectable representation of a decoded MAGE program. Finalized IR
containers are stored as tuples so source rendering and future execution read a
stable instruction sequence.
"""
struct SequentialProgram <: Function
    compiled::Function
    backend::Symbol
    steps::Vector{AbstractSequentialStep}
    outputs::Vector{SequentialOutput}
    node_to_tmp::Dict{Tuple, Symbol}
    skipped_duplicates::Vector{Tuple{Tuple, Symbol}}
    operation_order::Vector{Tuple}
    notes::Vector{String}
    input_types::Vector{Type}
    output_types::Vector{Type}
end

############################
# Node Identity And Names
############################

const _TMP_NAME_POOL = Symbol[Symbol("tmp$i") for i in 1:4096]
const _INPUT_NAME_POOL = Symbol[Symbol("x$i") for i in 1:4096]
const _OUTPUT_NAME_POOL = Symbol[Symbol("out$i") for i in 1:1024]

"""Return the interned symbol `:tmp\$i` from the preallocated pool when in range."""
@inline _tmp_name(i::Int)::Symbol =
    (1 <= i <= length(_TMP_NAME_POOL)) ? @inbounds(_TMP_NAME_POOL[i]) : Symbol("tmp$i")

"""Return the interned symbol `:x\$i` from the preallocated pool when in range."""
@inline _input_name(i::Int)::Symbol =
    (1 <= i <= length(_INPUT_NAME_POOL)) ? @inbounds(_INPUT_NAME_POOL[i]) : Symbol("x$i")

"""Return the interned symbol `:out\$i` from the preallocated pool when in range."""
@inline _output_name(i::Int)::Symbol =
    (1 <= i <= length(_OUTPUT_NAME_POOL)) ? @inbounds(_OUTPUT_NAME_POOL[i]) : Symbol("out$i")

const _SAFE_ID_CACHE = Ref(IdDict{Symbol, Symbol}())
const _SAFE_ID_LOCK = ReentrantLock()

"""
    sequential_node_key(node)

Build the identity used for deduplication and lookup. The key combines type,
printed id, x position, and y/type row because `id` alone is human-readable but
not a formal uniqueness contract.
"""
@inline function sequential_node_key(node::AbstractNode)::Tuple
    return (typeof(node), node.id, node.x_position, node.y_position)
end

"""Sanitize `name` into a valid Julia identifier symbol (uncached slow path)."""
function _compute_safe_identifier(name::Symbol)::Symbol
    text = String(name)
    cleaned_chars = map(collect(text)) do c
        return isletter(c) || isdigit(c) || c == '_' ? c : '_'
    end
    cleaned = String(cleaned_chars)

    if isempty(cleaned) || !(isletter(cleaned[1]) || cleaned[1] == '_')
        cleaned = "fn_" * cleaned
    end

    return Symbol(cleaned)
end

"""
    sequential_safe_identifier(name)

Sanitize a function name for generated source. The original `FunctionWrapper`
is still stored in `SequentialCallStep.fn`; this only affects display text.
"""
function sequential_safe_identifier(name::Symbol)::Symbol
    cached = get(_SAFE_ID_CACHE[], name, nothing)
    cached !== nothing && return cached
    cleaned = _compute_safe_identifier(name)
    lock(_SAFE_ID_LOCK) do
        old = _SAFE_ID_CACHE[]
        existing = get(old, name, nothing)
        existing !== nothing && return existing
        # Copy-on-write replacement so lock-free readers never observe a mutating IdDict.
        updated = copy(old)
        updated[name] = cleaned
        _SAFE_ID_CACHE[] = updated
        return cleaned
    end
end

"""
    sequential_display_name(wrapper)

Return the function name shown in generated source. Most functions use the
immutable wrapper name created by the library, while mutable function-like
objects can overload this hook when their human-readable name changes later.

Example: a wrapper named `add` renders as `add`.
"""
function sequential_display_name(wrapper::FunctionWrapper)::Symbol
    return sequential_safe_identifier(wrapper.name)
end

"""
    sequential_node_type(node, model_architecture)

Resolve the declared type of a node using the same convention as decode/evaluate:
shared inputs use `inputs_types`; all other nodes use their chromosome y row.
"""
function sequential_node_type(
        node::AbstractNode,
        model_architecture::modelArchitecture,
    )::Type
    if node isa InputNode
        return model_architecture.inputs_types[node.x_position]
    end

    return model_architecture.chromosomes_types[node.y_position]
end

"""
    sequential_return_type_policy(state, return_type)

Translate the compile-time `safe` choice into the visible `safe_call` policy.
"""
function sequential_return_type_policy(
        state::SequentialBuildState,
        return_type::Type,
    )::SequentialReturnTypePolicy
    return state.assert_return_types ? return_type : NoTypeAssertion()
end

############################
# Reference Building
############################

"""
    sequential_ref_for_node(state, node)

Convert a MAGE node into the reference used by generated sequential code.

For computed nodes, this function does not infer a tmp number from position.
It looks up the tmp name already assigned in `state.node_to_tmp`. This is the
same mechanism that lets output aliases become `outN = tmpM`.
"""
function sequential_ref_for_node(
        state::SequentialBuildState,
        node::InputNode,
    )::SequentialProgramInputRef
    node_key = sequential_node_key(node)
    node_type = sequential_node_type(node, state.model_architecture)

    return SequentialProgramInputRef(
        node.x_position,
        _input_name(node.x_position),
        node_type,
        node_key,
    )
end

function sequential_ref_for_node(
        state::SequentialBuildState,
        node::ConstantNode,
    )::SequentialTmpRef
    node_key = sequential_node_key(node)
    idx = get(state.node_to_idx, node, 0)
    if idx > 0
        return SequentialTmpRef(
            idx,
            _tmp_name(idx),
            sequential_node_type(node, state.model_architecture),
            node_key,
        )
    end

    existing = get(state.node_to_tmp, node_key, nothing)
    if existing !== nothing
        # Reusing constants through tmp refs keeps generated code single-assignment and easy to parse back.
        idx = tmp_index_from_name(existing)
        state.node_to_idx[node] = idx
        return SequentialTmpRef(
            idx,
            existing,
            sequential_node_type(node, state.model_architecture),
            node_key,
        )
    end

    tmp_idx = length(state.steps) + 1
    tmp_name = _tmp_name(tmp_idx)
    return_type = sequential_node_type(node, state.model_architecture)
    state.node_to_tmp[node_key] = tmp_name
    state.node_to_idx[node] = tmp_idx
    push!(state.operation_order, node_key)

    push!(
        state.steps,
        SequentialConstantStep(
            tmp_name,
            node_key,
            node,
            get_node_value(node),
            return_type,
        ),
    )

    return SequentialTmpRef(tmp_idx, tmp_name, return_type, node_key)
end

function sequential_ref_for_node(
        state::SequentialBuildState,
        node::CGPNode,
    )::SequentialTmpRef
    return sequential_ref_for_emitted_node(state, node)
end

function sequential_ref_for_node(
        state::SequentialBuildState,
        node::OutputNode,
    )::SequentialTmpRef
    return sequential_ref_for_emitted_node(state, node)
end

function sequential_ref_for_emitted_node(
        state::SequentialBuildState,
        node::Union{CGPNode, OutputNode},
    )::SequentialTmpRef
    node_key = sequential_node_key(node)
    node_type = sequential_node_type(node, state.model_architecture)
    idx = get(state.node_to_idx, node, 0)
    if idx > 0
        return SequentialTmpRef(idx, _tmp_name(idx), node_type, node_key)
    end

    existing = get(state.node_to_tmp, node_key, nothing)
    # Decoded programs are already in execution order; a missing tmp means that invariant was broken.
    @assert existing !== nothing "Node $(node.id) was used before its tmp was emitted"
    idx = tmp_index_from_name(existing)
    state.node_to_idx[node] = idx
    return SequentialTmpRef(idx, existing, node_type, node_key)
end

"""Fast specialized resolution of one `OperationInput` into a sequential IR reference."""
@inline function _sequential_ref_for_input_fast(
        state::SequentialBuildState,
        input_nodes::Vector{InputNode},
        op_input::OperationInput,
        inputs_types,
        chrom_types,
    )::AbstractSequentialRef
    src = op_input.input
    if src isa CGPNode
        idx = get(state.node_to_idx, src, 0)
        if idx > 0
            return SequentialTmpRef(idx, _tmp_name(idx), chrom_types[src.y_position], sequential_node_key(src))
        end
        return sequential_ref_for_emitted_node(state, src)
    elseif src isa InputPromise
        input_idx = src.index_at
        if checkbounds(Bool, input_nodes, input_idx)
            input_node = @inbounds input_nodes[input_idx]
            x_pos = input_node.x_position
            return SequentialProgramInputRef(x_pos, _input_name(x_pos), inputs_types[x_pos], sequential_node_key(input_node))
        end
        _bad_opInput_extraction(input_idx)
        throw(ErrorException("Could not extract InputNode at index $input_idx"))
    else
        return sequential_ref_for_node(state, src::ConstantNode)
    end
end

"""
    sequential_ref_for_operation_input(state, program, op_input)

Resolve an `OperationInput` through the program's `SharedInput`, then map the
actual node to a sequential reference.
"""
function sequential_ref_for_operation_input(
        state::SequentialBuildState,
        program::Program,
        op_input::OperationInput,
    )::AbstractSequentialRef
    return _sequential_ref_for_input_fast(
        state,
        program.program_inputs.inputs,
        op_input,
        state.model_architecture.inputs_types,
        state.model_architecture.chromosomes_types,
    )
end

############################
# Compiler Passes
############################

"""
    next_tmp_name(state)

Return the next tmp name. Tmp numbering follows emitted body-step order so
source order and metadata order stay aligned.
"""
function next_tmp_name(state::SequentialBuildState)::Symbol
    return _tmp_name(length(state.steps) + 1)
end

"""
    tmp_index_from_name(tmp_name)

Recover the numeric tmp slot from compiler-created names. Runtime refs store
this index so the interpreter never has to parse names during execution.
"""
function tmp_index_from_name(tmp_name::Symbol)::Int
    text = String(tmp_name)
    @assert startswith(text, "tmp") "Expected compiler tmp name, got $tmp_name"
    return parse(Int, text[4:end])
end

"""Function-barrier worker that emits deduplicated body steps for one `Program`'s operations."""
function _append_body_ops!(
        state::SequentialBuildState,
        ops::AbstractVector,
        input_nodes::Vector{InputNode},
        inputs_types,
        chrom_types,
    )::Nothing
    node_to_idx = state.node_to_idx
    node_to_tmp = state.node_to_tmp
    steps = state.steps
    skipped_duplicates = state.skipped_duplicates
    operation_order = state.operation_order
    assert_return_types = state.assert_return_types

    for operation in ops
        node = operation.calling_node
        idx = get(node_to_idx, node, 0)
        if idx > 0
            # Multiple output paths can reach the same active node; one tmp should compute it once.
            push!(skipped_duplicates, (sequential_node_key(node), _tmp_name(idx)))
            continue
        end

        node_key = sequential_node_key(node)
        existing = get(node_to_tmp, node_key, nothing)
        if existing !== nothing
            node_to_idx[node] = tmp_index_from_name(existing)
            push!(skipped_duplicates, (node_key, existing))
            continue
        end

        # Input resolution may emit constant tmp steps, so the call tmp is assigned after inputs are known.
        op_inputs = operation.inputs
        n_inputs = length(op_inputs)
        input_refs = Vector{AbstractSequentialRef}(undef, n_inputs)
        for k in 1:n_inputs
            @inbounds input_refs[k] = _sequential_ref_for_input_fast(
                state, input_nodes, op_inputs[k], inputs_types, chrom_types)
        end

        return_type = chrom_types[node.y_position]
        tmp_idx = length(steps) + 1
        tmp_name = _tmp_name(tmp_idx)
        node_to_tmp[node_key] = tmp_name
        node_to_idx[node] = tmp_idx
        push!(operation_order, node_key)

        wrapper = operation.fn
        display_name = wrapper.fn isa Function ? sequential_safe_identifier(wrapper.name) : sequential_display_name(wrapper)
        # Branch explicitly on `assert_return_types` instead of binding a `Union{Type, NoTypeAssertion}`
        # local so the constructor call stays statically typed without boxing.
        if assert_return_types
            push!(
                steps,
                SequentialCallStep(
                    tmp_name,
                    node_key,
                    node,
                    wrapper,
                    display_name,
                    input_refs,
                    return_type,
                    return_type,
                ),
            )
        else
            push!(
                steps,
                SequentialCallStep(
                    tmp_name,
                    node_key,
                    node,
                    wrapper,
                    display_name,
                    input_refs,
                    return_type,
                    NoTypeAssertion(),
                ),
            )
        end
    end
    return nothing
end

"""
    append_body_steps!(state, program)

First compiler pass: emit tmp assignments for every decoded operation,
including `OutputNode` operations. Output nodes can call real functions, so the
IR preserves that computation and lets the final output alias point to the
emitted tmp.
"""
function append_body_steps!(
        state::SequentialBuildState,
        program::Program,
    )::Nothing
    return _append_body_ops!(
        state,
        program.program,
        program.program_inputs.inputs,
        state.model_architecture.inputs_types,
        state.model_architecture.chromosomes_types,
    )
end

"""
    append_output_step!(state, output_index, program)

Second compiler pass: map one decoded output program to an `outN` alias.

A decoded `Program` ends with an `OutputNode` operation. The body pass emits
that operation as a normal tmp assignment because output nodes can call real
functions. This pass only looks up that already-emitted tmp and gives it the
stable public output name.

Running this pass after all body passes preserves the original
`IndividualPrograms` output order while still reusing shared tmp values.
"""
function append_output_step!(
        state::SequentialBuildState,
        output_index::Int,
        program::Program,
    )::Nothing
    @assert length(program) > 0 "Cannot compile an empty Program"

    last_operation = program.program[end]
    @assert last_operation.calling_node isa OutputNode "Expected Program to end with an OutputNode"
    source_ref = sequential_ref_for_node(state, last_operation.calling_node)

    push!(
        state.outputs,
        SequentialOutput(
            _output_name(output_index),
            source_ref,
            output_index,
            last_operation.calling_node,
        ),
    )

    return nothing
end

############################
# Source Rendering
############################

"""
    render_ref(ref)

Render one sequential reference as source text.
"""
render_ref(ref::SequentialProgramInputRef)::String = String(ref.name)
render_ref(ref::SequentialTmpRef)::String = String(ref.tmp_name)

"""
    render_return_type_policy(policy)

Render the visible `return_type` keyword used by generated `safe_call` lines.
"""
render_return_type_policy(policy::Type)::String = string(policy)
render_return_type_policy(::NoTypeAssertion)::String = "NoTypeAssertion()"

"""
    render_step_line(step)

Render one sequential assignment.
"""
function render_step_line(step::SequentialConstantStep)::String
    return "    $(step.tmp_name) = $(repr(step.value))"
end

function render_step_line(step::SequentialCallStep)::String
    args = join(render_ref.(step.inputs), ", ")
    return_type = render_return_type_policy(step.return_type_policy)
    return "    $(step.tmp_name) = safe_call($(step.display_name), $args; return_type=$return_type)"
end

"""
    render_output_line(output)

Render one output alias.
"""
function render_output_line(output::SequentialOutput)::String
    return "    $(output.output_name) = $(render_ref(output.source))"
end

"""
    render_return_line(outputs)

Render the return line. A one-output program still returns a singleton tuple so
the output container shape remains stable across one-output and multi-output
programs.
"""
function render_return_line(outputs)::String
    output_names = join((String(output.output_name) for output in outputs), ", ")

    if length(outputs) == 1
        output_names *= ","
    end

    return "    return ($output_names)"
end

"""
    render_sequential_source(state)

Render the complete Julia-like source.
"""
function render_sequential_source(state::SequentialBuildState)::String
    n_inputs = length(state.model_architecture.inputs_types)
    input_names = join(("x$i" for i in 1:n_inputs), ", ")

    lines = String["function sequential_program($input_names)"]
    append!(lines, render_step_line.(state.steps))
    append!(lines, render_output_line.(state.outputs))
    push!(lines, render_return_line(state.outputs))
    push!(lines, "end")

    return join(lines, "\n")
end

"""
    render_sequential_source(seq)

Render source from the finalized IR. This keeps the public source view tied to
the same steps and outputs that an IR backend executes.
"""
function render_sequential_source(seq::SequentialProgram)::String
    input_names = join(("x$i" for i in eachindex(seq.input_types)), ", ")

    lines = String["function sequential_program($input_names)"]
    append!(lines, render_step_line.(seq.steps))
    append!(lines, render_output_line.(seq.outputs))
    push!(lines, render_return_line(seq.outputs))
    push!(lines, "end")

    return join(lines, "\n")
end

############################
# Finalization
############################

"""
    not_lowered_yet(args...)

Placeholder runtime for checkpoint 1.
"""
function not_lowered_yet(args...)
    throw(ErrorException("SequentialProgram has no lowered compiled backend. Use the `:ir` backend or inspect `sequential_source(seq)`, `steps`, and metadata fields."))
end

############################
# IR Interpreter
############################

"""
    read_sequential_ref(ref, args, tmp_values)

Read one reference from call-local storage. Input refs read function arguments;
tmp refs read the local tmp vector populated by previous steps.
"""
function read_sequential_ref(
        ref::SequentialProgramInputRef,
        args::Tuple,
        ::Vector{Any},
    )
    return args[ref.input_index]
end

function read_sequential_ref(
        ref::SequentialTmpRef,
        ::Tuple,
        tmp_values::Vector{Any},
    )
    return tmp_values[ref.tmp_index]
end

"""
    interpret_step(step, args, tmp_values)

Execute one IR step without mutating the original decoded program nodes.
"""
function interpret_step(
        step::SequentialConstantStep,
        ::Tuple,
        ::Vector{Any},
    )
    return step.value
end

function interpret_step(
        step::SequentialCallStep,
        args::Tuple,
        tmp_values::Vector{Any},
    )
    input_values = Any[
        read_sequential_ref(input, args, tmp_values) for input in step.inputs
    ]
    return safe_call(step.fn, input_values...; return_type = step.return_type_policy)
end

"""
    interpret_sequential_program(seq, args...)

Thread-safe IR interpreter. All intermediate values live in a fresh local
`tmp_values` vector, so evaluating one `SequentialProgram` never writes into the
original `IndividualPrograms` node value slots.
"""
function interpret_sequential_program(seq::SequentialProgram, args...)
    @assert length(args) == length(seq.input_types) "Expected $(length(seq.input_types)) inputs, got $(length(args))"

    tmp_values = Vector{Any}(undef, length(seq.steps))
    for (idx, step) in enumerate(seq.steps)
        tmp_values[idx] = interpret_step(step, args, tmp_values)
    end

    return Tuple(
        read_sequential_ref(output.source, args, tmp_values) for output in seq.outputs
    )
end

"""
    finalize_sequential_program(state)

Render source and return the public result object.
"""
function finalize_sequential_program(state::SequentialBuildState)::SequentialProgram
    input_types = Type[state.model_architecture.inputs_types...]
    output_types = Type[output.source.type for output in state.outputs]

    return SequentialProgram(
        not_lowered_yet,
        :ir,
        copy(state.steps),
        copy(state.outputs),
        copy(state.node_to_tmp),
        copy(state.skipped_duplicates),
        copy(state.operation_order),
        copy(state.notes),
        input_types,
        output_types,
    )
end

"""Finalize `state` into a `SequentialProgram` by transferring ownership of its vectors without copying."""
function _finalize_sequential_program_move!(state::SequentialBuildState)::SequentialProgram
    input_types = Vector{Type}(state.model_architecture.inputs_types)
    output_types = Type[output.source.type for output in state.outputs]

    return SequentialProgram(
        not_lowered_yet,
        :ir,
        state.steps,
        state.outputs,
        state.node_to_tmp,
        state.skipped_duplicates,
        state.operation_order,
        state.notes,
        input_types,
        output_types,
    )
end

############################
# Public Compiler API
############################

"""
    build_trace_only_sequential_program(programs, model_architecture; safe=true)

Shared implementation for public compile methods.

`programs` is interpreted as one decoded `Program` per output. They are compiled
into one `SequentialProgram`, not one compiled function per output. A single
`SequentialBuildState` is intentionally shared across all programs so common
active nodes get one tmp assignment and all outputs can reuse it.
"""
function build_trace_only_sequential_program(
        programs::AbstractVector{<:AbstractProgram},
        model_architecture::modelArchitecture;
        safe::Bool = true,
    )::SequentialProgram
    state = SequentialBuildState(model_architecture; assert_return_types = safe)

    # Body first, with one shared state: this is what deduplicates computation across outputs.
    for program in programs
        append_body_steps!(state, program)
    end

    # Outputs second: output aliases can now look up any shared computed node in state.node_to_tmp.
    for (output_index, program) in enumerate(programs)
        append_output_step!(state, output_index, program)
    end

    return _finalize_sequential_program_move!(state)
end

"""
    compile_program(program, model_architecture, ml; safe=true)

Compile one decoded `Program` into trace-only sequential form. The `safe`
keyword controls whether generated `safe_call` lines request return-type
assertions.
"""
function compile_program(
        program::Program,
        model_architecture::modelArchitecture,
        ::MetaLibrary;
        safe::Bool = true,
    )::SequentialProgram
    return build_trace_only_sequential_program(Program[program], model_architecture; safe = safe)
end

"""
    compile_program(individual_programs, model_architecture, ml; safe=true)

Compile all outputs of one decoded `IndividualPrograms` object into one
trace-only sequential program.

This is the multi-output path. If an individual has N output nodes, decode gives
N `Program`s, but this method compiles them into a single source function that
returns `(out1, out2, ..., outN)`. Shared computation is emitted once.
"""
function compile_program(
        individual_programs::IndividualPrograms,
        model_architecture::modelArchitecture,
        ::MetaLibrary;
        safe::Bool = true,
    )::SequentialProgram
    return build_trace_only_sequential_program(individual_programs.programs, model_architecture; safe = safe)
end

"""
    compile_program(programs, model_architecture, ml; safe=true)

Compile an explicit vector of decoded programs into one trace-only sequential
program.
"""
function compile_program(
        programs::Vector{Program},
        model_architecture::modelArchitecture,
        ::MetaLibrary;
        safe::Bool = true,
    )::SequentialProgram
    return build_trace_only_sequential_program(programs, model_architecture; safe = safe)
end

"""
    sequential_source(seq)

Return the generated source text represented by a `SequentialProgram`.
"""
sequential_source(seq::SequentialProgram)::String = render_sequential_source(seq)

function Base.show(io::IO, seq::SequentialProgram)
    return print(io, sequential_source(seq))
end

function (seq::SequentialProgram)(args...)
    if seq.backend == :ir
        return interpret_sequential_program(seq, args...)
    end

    return seq.compiled(args...)
end
