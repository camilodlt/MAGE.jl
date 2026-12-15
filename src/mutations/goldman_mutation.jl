"""Return the current decoded material, or nothing while a call has no matching method."""
function _goldman_material(node, library, genome, shared_inputs, arch)
    check_functionning_node(node, library, genome, shared_inputs, arch) || return nothing
    return get_active_node_material(node, library, genome, shared_inputs, arch)
end

"""Collect mutable genes of the most specific call, including type genes on shared inputs."""
function _goldman_genes(node, genome, material)
    positions = extract_connexions_from_node(node)
    types = extract_connexions_types_from_node(node)
    genes = CGPElement[node[1]]
    used = 1  # the function is always the first material value
    for i in eachindex(positions)
        material !== nothing && used == length(material) && break  # without a method, allow all slots for repair
        push!(genes, positions[i], types[i])
        row = genome.genomes[types[i].value]
        used += positions[i].value <= row.starting_point ? 1 : 2  # shared inputs omit the type in get_active_node_material
    end
    return filter!(g -> !g.is_freezed && g.lowest_bound < g.highest_bound, genes)
end

"""Resample one current gene per step until the node works and its decoded material changes."""
function _goldman_cascade!(node, library, genome, shared_inputs, arch)
    before = _goldman_material(node, library, genome, shared_inputs, arch)
    current = before
    for step in 1:1000
        genes = _goldman_genes(node, genome, current)  # dispatch can change after any draw
        isempty(genes) && return (0, false)  # immutable active part
        gene = rand(genes)
        set_node_element_value!(gene, random_element_value(gene))  # equal draws also cost a step
        current = _goldman_material(node, library, genome, shared_inputs, arch)
        if current !== nothing && current != before
            return (step, false)
        end
    end
    fn = node[1]
    if fn.is_freezed || fn.lowest_bound == fn.highest_bound
        error("Cannot repair $(node.id) after 1000 steps with an immutable function gene")
    end
    set_node_element_value!(fn, 2)  # MAGE reserves function 2 for an input-free fallback
    return (1000, true)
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
            count, fallback = _goldman_cascade!(node, meta_library[row], child, shared_inputs, arch)
            if count == 0
                skipped += 1
                continue
            end
            steps += count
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
