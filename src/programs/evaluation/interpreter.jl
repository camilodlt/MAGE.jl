# -*- coding::utf-8 -*-
using Debugger
import ThreadPools
using MethodAnalysis
using IOCapture

"""Evaluate one output in program order, retaining the node values until reset."""
function evaluate_program(
        program::Program,
        chromosomes_types::Vector{<:T},
        metalibrary::MetaLibrary,
        safe::Bool = true
    )::Any where {T <: Type}
    calling_node = nothing
    @assert length(program) > 0
    @debug "Program Length $(length(program))"
    @timeit_debug to "Eval Prog. loop" begin
        si = program.program_inputs
        for operation in program
            return_type = Any
            if safe
                return_type = chromosomes_types[operation.calling_node.y_position]
            end
            _run_op(operation, si, return_type)
        end
        calling_node = program.program[end].calling_node
    end

    @assert calling_node isa OutputNode "Last node is not Output Node?"
    return get_node_value(calling_node)
end

"""Reject operations without an interpreter implementation."""
function _run_op(::AbstractOperation, ::SharedInput, return_type::Type{T}) where {T}
    throw("NOT IMPLEMENTED")
end

"""Evaluate an operation once even when several outputs need its result."""
function _run_op(operation::Operation, program_inputs::SharedInput, return_type::Type{T}) where {T}
    fn, calling_node, inputs = (operation.fn, operation.calling_node, operation.inputs)
    return if calling_node.value === nothing
        @timeit_debug to "Extract inputs for eval" inputs_values =
            _extract_inputs_for_eval(inputs, program_inputs)

        fname = fn.name
        @debug "Evaluating $fname"

        @timeit_debug to "Calc res" res = evaluate_fn_wrapper(fn, inputs_values)
        @assert res isa return_type "$(fname) $(typeof.(inputs_values))"
        if !(res isa return_type)
            if isinteractive() && isdefined(Main, :infiltrate)
                Main.infiltrate(@__MODULE__, Base.@locals, @__FILE__, @__LINE__)
            end
        end
        @timeit_debug to "Calc set res" t = @elapsed set_node_value!(calling_node, res)
    end
end

"""Resolve a node or input promise to its current value."""
@inline function _extract_input_for_eval(input::OperationInput, program_inputs::SharedInput)
    R_node = _extract_input_node_from_operationInput(program_inputs, input)
    node = @unwrap_or R_node throw(
        ErrorException("Could not extract the input from operation."),
    )
    return get_node_value(node)
end

"""Collect the arguments in operation order."""
@inline function _extract_inputs_for_eval(
        inputs::Vector{OperationInput},
        program_inputs::SharedInput,
    )::Vector
    inputs_values =
        ntuple(i -> _extract_input_for_eval(inputs[i], program_inputs), length(inputs))
    return collect(inputs_values)
end

"""Evaluate all outputs of one individual without clearing its nodes."""
function evaluate_individual_programs(
        individual_programs::IndividualPrograms,
        chromosomes_types::Vector{<:T},
        metalibrary::MetaLibrary,
        safe::Bool = true
    )::Vector{<:Any} where {T <: Type}
    @timeit_debug to "eval_ind_progs. eval each prog" @inbounds begin
        outs = ntuple(
            i -> evaluate_program(individual_programs[i], chromosomes_types, metalibrary, safe),
            length(individual_programs.programs),
        )
        ind_outputs = collect(outs)
    end
    return ind_outputs
end

"""Read one individual and clear its intermediate results."""
function eval_and_reset(
        idx_ind::Int,
        population_programs::PopulationPrograms,
        model_architecture::modelArchitecture,
        metalibrary::MetaLibrary,
        safe::Bool = true
    )
    ind_p = population_programs[idx_ind]
    o = evaluate_individual_programs(
        ind_p,
        model_architecture.chromosomes_types,
        metalibrary,
        safe
    )
    reset_programs!(ind_p)
    return o
end
"""Measure individual evaluation, excluding reset."""
function eval_and_reset_with_time(
        idx_ind::Int,
        population_programs::PopulationPrograms,
        model_architecture::modelArchitecture,
        metalibrary::MetaLibrary,
        safe::Bool = true
    )
    ind_p = population_programs[idx_ind]
    t = @elapsed o = evaluate_individual_programs(
        ind_p,
        model_architecture.chromosomes_types,
        metalibrary,
        safe
    )
    reset_programs!(ind_p)
    return (o, t)
end

"""Run the reference interpreter on an already injected sample and reset the population."""
function evaluate_population_programs(
        population_programs::PopulationPrograms,
        model_architecture::modelArchitecture,
        metalibrary::MetaLibrary,
        safe::Bool = true
    )
    n_individuals = length(population_programs)
    @assert n_individuals > 0 "No individuals to evaluate"
    @timeit_debug to "evaluate_population_programs. Eval inds Tuple" begin
        os = ntuple(
            i ->
            eval_and_reset(i, population_programs, model_architecture, metalibrary),
            length(population_programs),
        )
        pop_outputs = collect(os)
        MAGE.reset_programs!(population_programs)
    end
    return pop_outputs
end

"""Return reference outputs and one elapsed time per individual."""
function evaluate_population_programs_with_time(
        population_programs::PopulationPrograms,
        model_architecture::modelArchitecture,
        metalibrary::MetaLibrary,
        safe::Bool = true
    )
    n_individuals = length(population_programs)
    @assert n_individuals > 0 "No individuals to evaluate"
    @timeit_debug to "evaluate_population_programs. Eval inds Tuple" begin
        os = ntuple(
            i -> eval_and_reset_with_time(
                i,
                population_programs,
                model_architecture,
                metalibrary,
                safe
            ),
            length(population_programs),
        )
        pop_outputs = collect(os)
        MAGE.reset_programs!(population_programs)
    end
    return collect(ntuple(i -> os[i][1], n_individuals)),
        collect(ntuple(i -> os[i][2], n_individuals))


end

"""Reference strategy using the original decoded programs, one individual at a time."""
struct InterpreterEvaluator <: PopulationEvaluator end

"""A task's private nodes and input slots for the legacy interpreter."""
struct InterpreterState
    programs::PopulationPrograms
    architecture::modelArchitecture
    library::MetaLibrary
end

"""Copy once per worker so injection and reset never mutate the caller's nodes."""
function _interpreter_state(programs, architecture, library)
    private = deepcopy(programs)
    reset_programs!(private)
    return InterpreterState(private, architecture, library)
end

"""Inject a single sample without promoting heterogeneous inputs."""
function _reference_sample!(state, sample, ::Nothing, column)
    replace_shared_inputs!(state.programs, Any[sample...])
    return evaluate_population_programs(state.programs, state.architecture, state.library)
end

"""Keep the reference interpreter's per-individual timings."""
function _reference_sample!(state, sample, times, column)
    replace_shared_inputs!(state.programs, Any[sample...])
    outputs, elapsed = evaluate_population_programs_with_time(state.programs, state.architecture, state.library)
    times[:, column] = elapsed
    return outputs
end

"""Copy one individual's output vector into the shared matrix layout."""
function _write_reference!(outputs, values, individual, column)
    outputs === nothing && return
    for (k, value) in enumerate(values)
        outputs[k][individual, column] = _owned(value)
    end
end

"""Run the original population calls when intermediate results are not requested."""
function _evaluate_samples!(state::InterpreterState, samples, outputs, ::Nothing, times)
    for (column, sample) in enumerate(samples)
        values = _reference_sample!(state, sample, times, column)
        for (i, individual) in enumerate(values)
            _write_reference!(outputs, individual, i, column)
        end
    end
end

"""Read the same individual calls before reset clears their intermediate values."""
function _evaluate_samples!(state::InterpreterState, samples, outputs, recorders, times)
    nodes = [_local_nodes(individual) for individual in state.programs]
    types = state.architecture.chromosomes_types
    for (column, sample) in enumerate(samples)
        replace_shared_inputs!(state.programs, Any[sample...])
        for (i, individual) in enumerate(state.programs)
            try
                if times === nothing
                    values = evaluate_individual_programs(individual, types, state.library)
                else
                    times[i, column] = @elapsed values = evaluate_individual_programs(individual, types, state.library)
                end
                _write_reference!(outputs, values, i, column)
                for (id, node) in enumerate(nodes[i])
                    _record_step_value!(recorders[i], id, column, get_node_value(node))
                end
            finally
                reset_programs!(individual)
            end
        end
    end
end

"""Stream the original result vectors to a fitter endpoint without storing a prediction tensor."""
function _evaluate_losses!(tracker, batch, width, programs, arch, library, endpoint)
    count = min(Threads.nthreads(), cld(length(batch), width))
    states = [_interpreter_state(programs, arch, library) for _ in 1:count]
    _foreach_chunk!(states, length(batch), width) do state, columns
        losses = view(tracker, :, columns)
        for (index, column) in enumerate(columns)
            x, y = batch[column]
            replace_shared_inputs!(state.programs, x)
            outputs = evaluate_population_programs(state.programs, arch, library)
            fitness = endpoint(outputs, y)
            add_pop_loss_to_ind_tracker!(losses, index, get_endpoint_results(fitness))
        end
    end
end
