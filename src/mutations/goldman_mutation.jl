"""Allocate scratch once per child so neutral picks can reuse the same buffers."""
_goldman_scratch() = (types=Type[], before=Int[], current=Int[], saved=Int[], genes=CGPElement[])

"""Write the most specific call's material into a reusable buffer, or return nothing for an invalid call."""
function _goldman_material!(material, types, node, library, genome, arch)
    genes = node.node_material.material::Vector{CGPElement}  # function followed by position/type pairs
    last(genes).element_type == PARAMETER && error("No test for params in active material")
    empty!(types)
    for i in 2:2:length(genes)
        pos = genes[i].value::Int
        row = genome.genomes[genes[i + 1].value::Int]::SingleGenome
        if pos <= row.starting_point
            push!(types, arch.inputs_types[pos])  # input types come from the architecture
        else
            source = row.chromosome[pos - row.starting_point]
            push!(types, arch.chromosomes_types[source.y_position])  # follow cross-chromosome connections
        end
    end
    index = genes[1].value::Int
    fn = library[index].fn
    signature = Tuple{types...}  # dispatch sees all slots, including trailing arguments
    hasmethod(fn, signature) || return nothing
    arity = which(fn, signature).nargs - 2  # exclude the function and trailing varargs
    empty!(material)
    push!(material, index)
    for i in 2:2:2*arity
        pos = genes[i].value::Int
        row = genes[i + 1].value::Int
        push!(material, pos)
        if pos > (genome.genomes[row]::SingleGenome).starting_point
            push!(material, row)  # shared inputs omit the type in get_active_node_material
        end
    end
    return material
end

"""Collect mutable genes of the most specific call, omitting types ignored by shared inputs."""
function _goldman_genes(node, genome, material, genes=CGPElement[])
    elements = node.node_material.material::Vector{CGPElement}
    empty!(genes)
    push!(genes, elements[1])
    used = 1  # the function is always the first material value
    for i in 2:2:length(elements)
        material !== nothing && used == length(material) && break  # without a method, allow all slots for repair
        push!(genes, elements[i])
        row = genome.genomes[elements[i + 1].value::Int]::SingleGenome
        used += 1
        if elements[i].value > row.starting_point
            push!(genes, elements[i + 1])  # only chromosome connections read a type gene
            used += 1
        end
    end
    return filter!(g -> !g.is_freezed && g.lowest_bound < g.highest_bound, genes)
end

"""Resample one current gene per step until the node works and its decoded material changes."""
function _goldman_cascade!(node, library, genome, arch, scratch)
    fn = node[1]::CGPElement
    immutable = fn.is_freezed || fn.lowest_bound == fn.highest_bound
    if immutable
        empty!(scratch.saved)
        for gene in node.node_material.material
            push!(scratch.saved, gene.value)  # invalid calls can also change previously unread slots
        end
    end
    before = _goldman_material!(scratch.before, scratch.types, node, library, genome, arch)
    current = before
    for step in 1:1000
        genes = _goldman_genes(node, genome, current, scratch.genes)  # dispatch can change after any draw
        isempty(genes) && return (0, false, true)  # immutable active part
        gene = rand(genes)
        value = random_element_value(gene)
        while value == gene.value
            value = random_element_value(gene)  # redraw the same gene without spending a step
        end
        set_node_element_value!(gene, value)
        current = _goldman_material!(scratch.current, scratch.types, node, library, genome, arch)
        if current !== nothing && current != before
            return (step, false, false)
        end
    end
    if immutable
        for (gene, value) in zip(node.node_material.material, scratch.saved)
            gene.value = value  # restore in place to preserve gene identity
        end
        @warn "Restored $(node.id) after 1000 steps because its function is immutable"
        return (1000, false, true)  # count the work but skip the restored pick
    end
    set_node_element_value!(fn, 2)  # MAGE reserves function 2 for an input-free fallback
    return (1000, true, false)
end

"""Group active columns by chromosome so each represented chromosome has equal probability."""
function _goldman_active_rows(entry, genome)
    rows = [Int[] for _ in genome.genomes]
    for (row, col) in entry.positions
        push!(rows[row], col)
    end
    return findall(!isempty, rows), rows
end

"""Generalise Goldman and Punch's single active mutation to k active node mutations with cascading node repair."""
function goldman_mutation!(
    child::UTGenome,
    k::Integer,
    arch::modelArchitecture,
    meta_library::MetaLibrary,
    shared_inputs::SharedInput;
    mutate_inactive::Bool = true,
    active_positions::Union{Nothing,ActiveNodeCacheEntry} = nothing,
)
    k >= 1 || throw(ArgumentError("Expected k >= 1, got $k"))
    entry = isnothing(active_positions) ? ActiveNodeCacheEntry() : active_positions
    if !active_cache_matches(entry, child)
        programs = decode_with_output_nodes(child, meta_library, arch, shared_inputs)
        capture_active_nodes!(entry, child, programs)
    end
    target = min(k, length(entry.positions))  # clamp once against the parent
    active = neutral = skipped = fallbacks = steps = 0
    scratch = _goldman_scratch()
    picks = 0
    while active < target
        if !mutate_inactive
            rows, columns = _goldman_active_rows(entry, child)
        end
        invalidate_active_nodes!(entry)  # retain positions locally, but never expose a stale valid entry on error
        while true
            picks += 1
            if picks > 100_000
                error("Goldman mutation exhausted 100_000 picks: k=$k, target=$target, active=$active, neutral=$neutral, skipped=$skipped, remaining active nodes=$(length(entry.positions))")
            end
            if mutate_inactive
                row = rand(eachindex(child.genomes))
                col = rand(eachindex(child.genomes[row].chromosome))
            else
                row = rand(rows)
                col = rand(columns[row])
            end
            node = child.genomes[row].chromosome[col]
            if node isa ConstantNode
                skipped += 1
                continue
            end
            count, fallback, skip = _goldman_cascade!(node, meta_library[row], child, arch, scratch)
            steps += count
            if skip
                skipped += 1
                continue
            end
            fallbacks += fallback
            if (row, col) in entry.positions
                active += 1
                break  # only an active mutation can change reachability
            end
            neutral += 1
        end
        if active < target
            programs = decode_with_output_nodes(child, meta_library, arch, shared_inputs)
            capture_active_nodes!(entry, child, programs)  # resample from the new graph, including previous hits
        end
    end
    return (; active, neutral, skipped, fallbacks, steps)
end
