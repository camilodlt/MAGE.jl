using StatsBase: sample
using Statistics

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# GA Default Population Callback
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

abstract type Abstract_GA_POP_ARGS end

"""
    GA_POP_ARGS(population, generation, run_config, model_architecture, node_config,
                meta_library, ind_performances, elite_idx; extras = Dict())

Everything [`ga_population_callback`](@ref) needs, in one object.

The GA callbacks take a single args struct instead of a long positional
argument list, so that a custom callback can be written against a stable
signature. `ind_performances` must have exactly one entry per individual, and
`elite_idx` lists the indices selected as elites in the previous generation.
"""
struct GA_POP_ARGS <: Abstract_GA_POP_ARGS
    population::Population
    generation::Int
    run_config::RunConfGA
    model_architecture::modelArchitecture
    node_config::nodeConfig
    meta_library::MetaLibrary
    fitnesses::Vector{Float64}
    elite_idx::Vector{Int}
    extras::Dict

    function GA_POP_ARGS(
            population::Population,
            generation::Int,
            run_config::RunConfGA,
            model_architecture::modelArchitecture,
            node_config::nodeConfig,
            meta_library::MetaLibrary,
            fitnesses::Vector{Float64},
            elite_idx::Vector{Int};
            extras::Dict = Dict(),
        )
        @assert length(fitnesses) == length(population) "The nb of fitnesses (per elite ind.) do not correspond to the number of individuals in the population. $(length(fitnesses)) vs $(length(population))"

        return new(
            population,
            generation,
            run_config,
            model_architecture,
            node_config,
            meta_library,
            fitnesses,
            elite_idx,
            extras,
        )
    end
end

"""
    tournament_winner(beats, n, k)

Index of the winner of a size-`k` tournament among `1:n`, where `beats(i, j)` says
whether `i` is strictly better than `j`.

Entrants are drawn with replacement, so the cost depends on `k` and not on `n`. With
`k >= n` everyone competes, and the first best index wins.
"""
function tournament_winner(beats::F, n::Int, k::Int) where {F}
    everyone = k >= n
    best = everyone ? 1 : rand(1:n)
    for draw in 2:(everyone ? n : k)
        i = everyone ? draw : rand(1:n)
        beats(i, best) && (best = i)
    end
    return best
end

"""
    tournament_winners!(winners, beats, n, k)
    tournament_winners!(winners, fitnesses, k)

Fill `winners` with the indices of independent size-`k` tournament winners (lower
fitness is better). With `k >= n` the single winner is searched for only once.
"""
function tournament_winners!(winners::AbstractVector{Int}, beats::F, n::Int, k::Int) where {F}
    k >= n && return fill!(winners, tournament_winner(beats, n, k))
    for j in eachindex(winners)
        winners[j] = tournament_winner(beats, n, k)
    end
    return winners
end

tournament_winners!(winners::AbstractVector{Int}, fitnesses::Vector{Float64}, k::Int) =
    tournament_winners!(winners, (i, j) -> fitnesses[i] < fitnesses[j], length(fitnesses), k)

function tournament_selection(
        population::Population,
        tournament_size::Int,
        fitnesses::Vector{Float64};
        return_idx = false,
    )::Union{UTGenome, Tuple{UTGenome, Int}}
    index_best = tournament_winner((i, j) -> fitnesses[i] < fitnesses[j], length(population), tournament_size)
    return if return_idx
        population[index_best], index_best
    else
        population[index_best]
    end
end


"""
    ga_population_callback(pop_args::GA_POP_ARGS) -> Population

Build the next generation: keep the `n_elite` elites, then fill `n_new` slots by
tournament selection of size `tournament_size` among them.

The returned population has `n_elite + n_new` individuals, elites first.
"""
function ga_population_callback(pop_args::GA_POP_ARGS)::Population
    Config = pop_args.run_config
    Pop = pop_args.population
    n_elite = Config.n_elite
    pop_size = n_elite + Config.n_new
    inds = Vector{MAGE.UTGenome}(undef, pop_size)

    @show pop_args.elite_idx
    @show length(Pop)

    # Truncation
    for (elite_ith, elite_ind) in enumerate(pop_args.elite_idx)
        inds[elite_ith] = Pop[elite_ind]
    end

    # Tournament
    winners = tournament_winners!(Vector{Int}(undef, Config.n_new), pop_args.fitnesses, Config.tournament_size)
    for (ith_new, winner) in enumerate(winners)
        inds[n_elite + ith_new] = deepcopy(Pop[winner])
    end
    return Population(inds)
end

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# Default Mutation Callback
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#


# function default_mutation_callback(population::Population, args...)
#     run_config = args[2]
#     model_architecture = args[3]
#     meta_library = args[5]
#     shared_inputs = args[6]
#     @assert run_config isa runConf
#     @assert shared_inputs isa SharedInput
#     @assert meta_library isa MetaLibrary
#     @assert model_architecture isa modelArchitecture

#     # chromosomes_types = model_architecture.chromosomes_types
#     # input_types = model_architecture.inputs_type_idx
#     for individual in population
#         standard_mutate!(
#             individual,
#             run_config,
#             model_architecture,
#             meta_library,
#             shared_inputs,
#         )
#     end
#     return population
# end

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# Default Mutation Callback (Numbered)
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

# function default_numbered_mutation_callback(population::Population, args...)
#     run_config = args[2]
#     model_architecture = args[3]
#     meta_library = args[5]
#     shared_inputs = args[6]
#     @assert run_config isa runConf
#     @assert shared_inputs isa SharedInput
#     @assert meta_library isa MetaLibrary
#     @assert model_architecture isa modelArchitecture

#     # chromosomes_types = model_architecture.chromosomes_types
#     # input_types = model_architecture.inputs_type_idx
#     for individual in population
#         numbered_mutation!(
#             individual,
#             run_config,
#             model_architecture,
#             meta_library,
#             shared_inputs,
#         )
#     end
#     return population
# end

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# Default Mutation Callback (Numbered)
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

abstract type Abstract_GA_MUTATION_ARGS end

"""
    GA_MUTATION_ARGS(population, generation, run_config, model_architecture, node_config,
                     meta_library, shared_inputs; extras = Dict())

Arguments handed to the GA mutation callbacks
([`ga_numbered_new_material_mutation_callback`](@ref),
[`ga_output_mutation_callback`](@ref)).

The elites sit at the front of `population` and are never mutated.
"""
struct GA_MUTATION_ARGS <: Abstract_GA_MUTATION_ARGS
    population::Population
    generation::Int
    run_config::RunConfGA
    model_architecture::modelArchitecture
    node_config::nodeConfig
    meta_library::MetaLibrary
    shared_inputs::SharedInput
    extras::Dict

    function GA_MUTATION_ARGS(
            population::Population,
            generation::Int,
            run_config::RunConfGA,
            model_architecture::modelArchitecture,
            node_config::nodeConfig,
            meta_library::MetaLibrary,
            shared_inputs::SharedInput;
            extras = Dict(),
        )
        return new(
            population,
            generation,
            run_config,
            model_architecture,
            node_config,
            meta_library,
            shared_inputs,
            extras,
        )
    end
end

"""
    ga_numbered_new_material_mutation_callback(args::Abstract_GA_MUTATION_ARGS) -> Union{Population, Nothing}

Apply [`new_material_mutation!`](@ref) to every non-elite individual, leaving the
first `n_elite` untouched.
"""
function ga_numbered_new_material_mutation_callback(
        args::Abstract_GA_MUTATION_ARGS,
    )::Union{Population, Nothing}
    Config = args.run_config
    fs = fieldnames(typeof(Config))
    :n_elite in fs ? n_elite = Config.n_elite : (return nothing)
    Pop = args.population
    Pop_subset = @view Pop.pop[(n_elite + 1):end] # only mutate the rest of the population, not the elite, truncated, part.
    for individual in Pop_subset
        new_material_mutation!(
            individual,
            args.run_config,
            args.model_architecture,
            args.meta_library,
            args.shared_inputs,
        )
    end
    return Pop
end

# FOR GA
function (rm::racing_mutation)(args::Abstract_GA_MUTATION_ARGS)::Union{Population, Nothing}
    Config = args.run_config
    fs = fieldnames(typeof(Config))
    :n_elite in fs ? n_elite = Config.n_elite : (return nothing)
    Pop = args.population
    Pop_subset = @view Pop.pop[(n_elite + 1):end] # only mutate the rest of the population, not the elite, truncated, part.
    for (i, individual) in enumerate(Pop_subset)
        @info "Racing ind $i"
        racing_mutation!(
            individual,
            args.run_config,
            args.model_architecture,
            args.meta_library,
            args.shared_inputs,
            rm,
        )
    end
    return Pop
end


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# Default Mutation Callback
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# function default_free_mutation_callback(population::Population, args...)
#     run_config = args[2]
#     model_architecture = args[3]
#     meta_library = args[5]
#     shared_inputs = args[6]
#     @assert run_config isa runConf
#     @assert shared_inputs isa SharedInput
#     @assert meta_library isa MetaLibrary
#     @assert model_architecture isa modelArchitecture

#     # chromosomes_types = model_architecture.chromosomes_types
#     # input_types = model_architecture.inputs_type_idx
#     for individual in population
#         free_mutate!(
#             individual,
#             run_config,
#             model_architecture,
#             meta_library,
#             shared_inputs,
#         )
#     end
#     return population
# end


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# Default Mutation Callback
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# function default_free_numbered_mutation_callback(population::Population, args...)
#     run_config = args[2]
#     model_architecture = args[3]
#     meta_library = args[5]
#     shared_inputs = args[6]
#     @assert run_config isa runConf
#     @assert shared_inputs isa SharedInput
#     @assert meta_library isa MetaLibrary
#     @assert model_architecture isa modelArchitecture

#     # chromosomes_types = model_architecture.chromosomes_types
#     # input_types = model_architecture.inputs_type_idx
#     for individual in population
#         free_numbered_mutation!(
#             individual,
#             run_config,
#             model_architecture,
#             meta_library,
#             shared_inputs,
#         )
#     end
#     return population
# end

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# Default Mutation Callback
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# function correct_all_nodes_callback(population::Population, args...)
#     model_architecture = args[3]
#     meta_library = args[5]
#     shared_inputs = args[6]
#     @assert shared_inputs isa SharedInput
#     @assert meta_library isa MetaLibrary
#     @assert model_architecture isa modelArchitecture

#     for individual in population
#         correct_all_nodes!(individual, model_architecture, meta_library, shared_inputs)
#     end
#     return population
# end


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# Default Output Mutation Callback
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

"""
    ga_output_mutation_callback(args::Abstract_GA_MUTATION_ARGS) -> Union{Population, Nothing}

Mutate the output nodes of the non-elite individuals, each with probability
`run_config.output_mutation_rate`.
"""
function ga_output_mutation_callback(args::Abstract_GA_MUTATION_ARGS)::Union{Population, Nothing}
    Config = args.run_config
    fs = fieldnames(typeof(Config))
    :n_elite in fs ? n_elite = Config.n_elite : return nothing
    Pop = args.population
    Pop_subset = @view Pop.pop[(n_elite + 1):end] # only mutate the rest of the population, not the elite, truncated, part.
    for individual in Pop_subset
        for output_node in individual.output_nodes
            :output_mutation_rate in fieldnames(typeof(Config)) ?
                μ = Config.output_mutation_rate : return nothing
            if rand() < μ
                mutate_one_element_from_node!(output_node)
            end
        end
    end
    return Pop
end

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# Default Decoding Callbacks
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~#

# Normal Decoding Callback
# function default_decoding_callback(
#     population::Population,
#     generation::Int,
#     run_config::runConf,
#     model_architecture::modelArchitecture,
#     node_config::nodeConfig,
#     meta_library::MetaLibrary,
#     shared_inputs::SharedInput,
# )::PopulationPrograms
#     # Decoding all programs
#     population_programs = [
#         decode_with_output_nodes(
#             individual,
#             meta_library,
#             model_architecture,
#             shared_inputs,
#         ) for individual in population
#     ]

#     return PopulationPrograms(population_programs)
# end

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# Default FREE decoding
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~#

# Normal Decoding Callback
# function default_free_decoding_callback(
#     population::Population,
#     generation::Int,
#     run_config::runConf,
#     model_architecture::modelArchitecture,
#     node_config::nodeConfig,
#     meta_library::MetaLibrary,
#     shared_inputs::SharedInput,
# )::PopulationPrograms
#     # Decoding all programs
#     population_programs = [
#         free_decode_with_output_nodes(
#             individual,
#             meta_library,
#             model_architecture,
#             shared_inputs,
#         ) for individual in population
#     ]

#     return PopulationPrograms(population_programs)
# end

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# Default Elite selection Callbacks
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

abstract type Abstract_GA_SELECTION_ARGS end

"""
    GA_SELECTION_ARGS(ind_performances, population, generation, run_config,
                      model_architecture, node_config, meta_library, programs)

Arguments handed to [`ga_elite_selection_callback`](@ref).
"""
struct GA_SELECTION_ARGS <: Abstract_GA_SELECTION_ARGS
    ind_performances::Union{Vector{<:Number}, Vector{Vector{<:Number}}}
    population::Population
    generation::Int
    run_config::AbstractRunConf
    model_architecture::modelArchitecture
    node_config::nodeConfig
    meta_library::MetaLibrary
    programs::PopulationPrograms
end

"""
    ga_elite_selection_callback(args::Abstract_GA_SELECTION_ARGS) -> Union{Vector{Int}, Nothing}

Return the indices of the `n_elite` best individuals, best first.

`NaN` fitnesses are treated as `Inf`. Ties are broken in favour of the younger
individual, so a child that merely matches its parent still replaces it and the
search keeps drifting instead of stalling.

Multi-objective (Pareto) selection is not implemented here; see the NSGA-II
fitter for that.
"""
function ga_elite_selection_callback(args::Abstract_GA_SELECTION_ARGS)::Union{Vector{Int}, Nothing}
    :ind_performances in fieldnames(typeof(args)) ? F = args.ind_performances : return nothing
    :run_config in fieldnames(typeof(args)) ? R = args.run_config : return nothing
    n_fitnesses = length(F)
    @assert n_fitnesses == R.n_elite + R.n_new "During Selection, the size of the individual performances does not match that of the run config : ($(n_fitnesses) vs elite: $(R.n_elite) + new $(R.n_new))"
    if F[1] isa Vector
        throw(ErrorException("Pareto Front not implemented yet"))
    else
        # Fix nan
        F_ = deepcopy(F)
        indices = collect(1:length(F_))
        m = findall(isnan.(F_))
        F_[m] .= Inf # so Nan are the worst solutions

        # Prefer children to parent
        reverse!(indices)
        F_ = reverse(F_)

        # Select μ best
        order = sortperm(F_) # the correct sorting, where children have preference if same F
        indices = indices[order] # Original individual indices, sorted w.r.t. fitnesses
        μ_best = indices[begin:R.n_elite]
        return μ_best
    end
end


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
#                 CALLBACK CALLERS FOR GA                    #
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#


abstract type CallbackParameters end

"""
"""
function _make_ga_population(
        ga_args::GA_POP_ARGS,
        population_callbacks,
        args...,
    )::Tuple{Population, Float64}
    t = []
    for population_callback in population_callbacks
        fn = get_fn_from_symbol(population_callback)
        t_e = @elapsed pop = fn(ga_args)
        pop === nothing && throw("GA Pop function did not return a population")
        empty!(ga_args.population.pop)
        push!(ga_args.population.pop, pop.pop...) # replace pop for succequent calls
        push!(t, t_e)
    end
    tt = mean(t)
    @info "Time Population $tt"
    return tuple(ga_args.population, tt)
end

"""

Mutate the population

Returns the population and the time it took to make the final population
"""
function _make_ga_mutations!(
        ga_args::GA_MUTATION_ARGS,
        mutation_callbacks,
        args...,
    )::Tuple{Population, Float64}
    t = []
    for mutation_callback in mutation_callbacks
        fn = get_fn_from_symbol(mutation_callback)
        t_e = @elapsed pop = fn(ga_args)
        pop === nothing && throw("GA Mutation function did not return a population")
        # empty!(ga_args.population.pop)
        # push!(ga_args.population.pop, pop.pop...) # replace pop for succequent calls
        push!(t, t_e)
    end
    tt = isempty(t) ? 0.0 : mean(t)
    @info "Time Mutations $tt"
    return tuple(ga_args.population, tt)
end

"""
Mutate the ouput nodes of ALL the population

Returns the population and the time it took to make the final population
"""
function _make_ga_output_mutations!(
        ga_args::GA_MUTATION_ARGS,
        output_mutation_callbacks::FN_TYPE,
        args...,
    )::Tuple{Population, Float64}
    t = []
    for output_callback in output_mutation_callbacks
        fn = get_fn_from_symbol(output_callback)
        t_e = @elapsed pop = fn(ga_args)
        pop === nothing && throw("GA Out Mutation function did not return a population")
        # empty!(ga_args.population.pop)
        # push!(ga_args.population.pop, pop.pop...) # replace pop for succequent calls
        push!(t, t_e)
    end
    tt = mean(t)
    @info "Time Output Mutations $tt"
    return tuple(ga_args.population, tt)
end

# Decoding as 1 + \lambda


"""
Selects the best individual in the population.
Return its index.

Accepts multiple fns. The first one will output an elite idx.
The output will be reinjected in following calls
Either way, all calls have to return the elite_idx
"""
function _make_ga_elite_selection(
        ga_args::GA_SELECTION_ARGS,
        elite_selection_callbacks,
        args...,
    )::Tuple{Vector{Int}, Float64}
    t = []

    # FIRST CALL TO CREATE PROGRAMS
    first_callback = elite_selection_callbacks[1]
    fn = get_fn_from_symbol(first_callback)
    t_e = @elapsed elite_indices = fn(ga_args)
    elite_indices === nothing && throw(ErrorException("Problem in selection"))
    push!(t, t_e)

    # CONSECUTIVE CALLS
    for elite_selection_callback in elite_selection_callbacks[2:end]
        fn = get_fn_from_symbol(elite_selection_callback)
        t_e = @elapsed elite_idx = fn(ga_args, elite_indices)
        elite_idx === nothing && throw(ErrorException("Problem in selection"))
        elite_indices = elite_idx
        push!(t, t_e)
    end
    tt = mean(t)
    @info "Time Selection $tt"
    return tuple(elite_indices, tt)
end


########################################
############# EARLY STOP ###############
########################################

struct GA_EARLYSTOP_ARGS <: Abstract_GA_SELECTION_ARGS
    generation_loss_tracker::GenerationLossTracker
    ind_loss_tracker::AbstractIndLossTracker # either for MultiT or not
    ind_performances::Union{Vector{<:Number}, Vector{Vector{<:Number}}}
    population::Population
    generation::Int
    run_config::RunConfGA
    model_architecture::modelArchitecture
    node_config::nodeConfig
    meta_library::MetaLibrary
    shared_inputs::SharedInput
    programs::PopulationPrograms
    best_losses::Vector{Float64}
    best_programs::Vector{IndividualPrograms}
    elite_idx::Vector{Int}
end

"""
Make Early stop Calls
"""
function _make_ga_early_stop_callbacks_calls(
        early_stop_args::GA_EARLYSTOP_ARGS,
        early_stop_callbacks::FN_TYPE,
    )::Bool
    decisions = []
    t = []
    for early_stop_callback in early_stop_callbacks
        fn =
            early_stop_callback isa Symbol ? get_fn_from_symbol(early_stop_callback) :
            early_stop_callback
        t_e = @elapsed tmp_decision = fn(early_stop_args)
        push!(t, t_e)
        push!(decisions, tmp_decision)
    end
    @assert length(decisions) > 0 "The early stop decisions is empty. Early stop functions are not returning a decision"
    decision_time = mean(t)
    @debug "Early stop decision time $decision_time"
    decision = any(decisions)
    if decision
        @warn "Early stop decision $decision"
    else
        @debug "Early stop decision $decision"
    end
    return decision
end

"""

EVAL BUDGET for GA and MultiThreaded
"""
function (obj::eval_budget_early_stop)(ga_early_stop_args::GA_EARLYSTOP_ARGS)::Bool
    n_evals = _count_evals(ga_early_stop_args.ind_loss_tracker)
    if n_evals === nothing
        @error "Could not count evals for budget"
        return false
    end
    obj.cur_budget += n_evals
    decision = decide_max_budget(obj)
    @info "Eval Budget. Curr budget : $(obj.cur_budget)"
    return decision
end

"""
    ga_numbered_new_material_mutation_callback(args, cache, parent_cache, parent_indices; check=false)

Opt-in mutation callback for exact parent copies, elites first. parent_indices[i]
is the source slot whose genome was copied to destination i. Separate caches
allow arbitrary repeated parents without overwriting source metadata. Capture
parent_cache from evaluation programs before population replacement. check=true
compares every child with a fresh decode before mutation (diagnostic only).
For parallel variation, each task owns its destination slot and genome while
parent_cache stays read-only. Distinct-slot capture/copy/mutation is safe;
task-local default RNG draws remain schedule-dependent, as without the cache.
"""
function ga_numbered_new_material_mutation_callback(
        args::Abstract_GA_MUTATION_ARGS, cache::ActiveNodeCache,
        parent_cache::ActiveNodeCache, parent_indices::AbstractVector{<:Integer};
        check::Bool = false)::Union{Population, Nothing}
    :n_elite in fieldnames(typeof(args.run_config)) || return nothing
    pop = args.population
    @assert length(parent_indices) == length(pop)
    @assert length(cache.entries) >= length(pop)
    @assert cache !== parent_cache "Use separate source/destination caches"
    for i in eachindex(parent_indices)
        entry = cache[i]
        copy_active_nodes!(entry, parent_cache[parent_indices[i]])
        if check && active_cache_matches(entry, pop[i])
            check_active_nodes(entry, pop[i], args.meta_library, args.model_architecture, args.shared_inputs)
        end
        if i > args.run_config.n_elite
            new_material_mutation!(pop[i], args.run_config, args.model_architecture,
                args.meta_library, args.shared_inputs; active_positions=entry)
        end
    end
    return pop
end

"""
    ga_population_callback(args::GA_POP_ARGS, cache, parent_cache, parent_indices)

Standard GA selection with cache metadata copying and explicit parent indices.
parent_indices is a preallocated destination vector of n_elite+n_new integers.
Genomes use the standard callback's elite references/deepcopy behavior; pooled
runners may instead copy genomes themselves and call copy_active_nodes!.
"""
function ga_population_callback(args::GA_POP_ARGS, cache::ActiveNodeCache,
        parent_cache::ActiveNodeCache, parent_indices::AbstractVector{<:Integer})::Population
    @assert cache !== parent_cache "Use separate source/destination caches"
    config = args.run_config
    n = config.n_elite + config.n_new
    @assert length(parent_indices) == n
    @assert length(cache.entries) >= n
    inds = Vector{UTGenome}(undef, n)
    for (i, parent) in enumerate(args.elite_idx)
        inds[i] = args.population[parent]
        parent_indices[i] = parent
        copy_active_nodes!(cache[i], parent_cache[parent])
    end
    winners = tournament_winners!(Vector{Int}(undef, config.n_new), args.fitnesses, config.tournament_size)
    for (i, parent) in zip((config.n_elite + 1):n, winners)
        inds[i] = deepcopy(args.population[parent])
        parent_indices[i] = parent
        copy_active_nodes!(cache[i], parent_cache[parent])
    end
    return Population(inds)
end
