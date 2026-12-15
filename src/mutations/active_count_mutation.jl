"""Method arities for the most recent single-row library used by this task."""
struct _ActiveArityTable
    library::Library
    arch::modelArchitecture
    slots::Int
    version::UInt
    arities::Vector{Int}
end

"""Resolve method arities once for a single chromosome whose inputs all have the same type."""
function _active_arities(nodes, arch, meta_library)
    library = only(meta_library.libraries)::Library
    slots = length(first(nodes).node_material) ÷ 2  # one function followed by connection/type pairs
    version = library_decode_version()  # library edits invalidate method choices
    cache = get(task_local_storage(), _active_arities, nothing)  # keep one table per task without locking
    if cache isa _ActiveArityTable && cache.library === library && cache.arch === arch &&
            cache.slots == slots && cache.version == version
        return cache.arities
    end

    T = only(arch.chromosomes_types)
    all(==(T), arch.inputs_types) || throw(ArgumentError("Active-count mutation needs uniform input and chromosome types"))
    signature = Tuple{Vararg{T,slots}}  # every possible connection supplies T
    arities = Int[]
    for wrapper in library.library
        method = which(wrapper.fn, signature)  # verify every selectable function accepts these inputs
        push!(arities, method.nargs - 2)  # MAGE excludes the function and trailing varargs
    end
    task_local_storage(_active_arities, _ActiveArityTable(library, arch, slots, version, arities))
    return arities
end

"""Return a BitVector marking the parent's chromosome nodes reachable from its outputs."""
function active_node_mask(genome::UTGenome, arch::modelArchitecture, meta_library::MetaLibrary)
    chromosome = only(genome.genomes)::SingleGenome
    nodes = chromosome.chromosome::Vector{CGPNode}
    arities = _active_arities(nodes, arch, meta_library)
    mask = falses(length(nodes))
    for output in genome.output_nodes
        source = output[2].value - chromosome.starting_point  # inputs precede the chromosome
        source > 0 && (mask[source] = true)
    end
    for i in reverse(eachindex(nodes))  # feed-forward connections only point to earlier positions
        mask[i] || continue
        genes = nodes[i].node_material.material::Vector{CGPElement}
        for j in 1:arities[genes[1].value]
            source = genes[2j].value - chromosome.starting_point  # skip the interleaved type genes
            source > 0 && (mask[source] = true)
        end
    end
    return mask
end

"""Mutate a copy using its parent's mask and return the counts of active and neutral changes."""
function active_count_mutation!(
    child::UTGenome,
    mask::BitVector,
    k::Integer,
    arch::modelArchitecture,
    meta_library::MetaLibrary,
    shared_inputs::SharedInput,
)
    k >= 1 || throw(ArgumentError("Expected k >= 1, got $k"))
    nodes = only(child.genomes).chromosome::Vector{CGPNode}
    length(mask) == length(nodes) || throw(DimensionMismatch("Expected one mask bit per node"))
    target = Int(min(k, count(mask)))  # clamp before sampling, leaving the parent's mask intact
    target == 0 && return (0, 0)
    arities = _active_arities(nodes, arch, meta_library)
    changed = target > 1 ? Vector{CGPElement}(undef, target - 1) : nothing  # the final hit needs no record
    active = neutral = 0
    for _ in 1:100_000
        i = rand(eachindex(nodes))
        genes = nodes[i].node_material.material::Vector{CGPElement}
        slot = rand(0:arities[genes[1].value])  # read the current function even on repeat visits
        gene = genes[slot == 0 ? 1 : 2slot]  # zero selects the function, even indices select connections
        (gene.is_freezed || gene.lowest_bound == gene.highest_bound) && continue
        if mask[i] && changed !== nothing
            repeated = false
            for j in 1:active
                repeated |= changed[j] === gene  # a second hit could undo a counted change
            end
            repeated && continue
        end
        value = random_element_value(gene)
        while value == gene.value
            value = random_element_value(gene)  # retry this allele to preserve uniform node selection
        end
        set_node_element_value!(gene, value)
        if mask[i]
            active += 1
            active == target && return (active, neutral)
            changed[active] = gene  # only reached when another active change is needed
        else
            neutral += 1
        end
    end
    error("Active-count mutation exhausted 100_000 draws: k=$k, target=$target, active=$active, neutral=$neutral, nodes=$(length(nodes)), parent_active=$(count(mask))")
end

"""Compute the parent mask from an untouched child copy and apply active-count mutation."""
function active_count_mutation!(
    child::UTGenome,
    k::Integer,
    arch::modelArchitecture,
    meta_library::MetaLibrary,
    shared_inputs::SharedInput,
)
    mask = active_node_mask(child, arch, meta_library)
    return active_count_mutation!(child, mask, k, arch, meta_library, shared_inputs)
end
