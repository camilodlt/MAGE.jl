"""Store decoder results for one chromosome library and one ordered vector of argument types."""
mutable struct _ActiveSignature
    types::Vector{Type}
    wrappers::Vector{FunctionWrapper}
    arities::Vector{Int}
end

"""Cache by library, row, wrapper and complete input types since these determine decoder dispatch, resetting on library_decode_version changes (bump after direct method or ADF edits)."""
struct _ActiveArityTable
    version::UInt
    libraries::MetaLibrary
    signatures::Vector{Vector{_ActiveSignature}}
end

"""Reuse dispatch results within one task until MAGE invalidates library metadata."""
function _active_arities(meta_library)
    version = library_decode_version()
    table = get(task_local_storage(), _active_arities, nothing)
    if !(table isa _ActiveArityTable) || table.version != version || table.libraries !== meta_library
        table = _ActiveArityTable(version, meta_library, [_ActiveSignature[] for _ in meta_library.libraries])
        task_local_storage(_active_arities, table)
    end
    return table
end

"""Ask the decoder about a new signature, recording incompatible proposals as -1."""
function _resolve_active_arity(types, fn, node)
    inputs = [(; type=t) for t in types]  # decoder diagnostics only read the type field
    arity = with_logger(NullLogger()) do  # an incompatible proposal is an expected miss
        try
            _decode_method(fn, Tuple{types...}, node, inputs).nargs - 2  # decoder excludes self and trailing varargs
        catch err
            err isa MethodError || err isa ErrorException || rethrow()  # which throws on missing or ambiguous methods
            -1
        end
    end
    0 <= arity <= length(types) || (arity = -1)  # reject calls that would overrun the decoder's input slice
    return arity
end

"""Read MAGE's concrete node vectors without boxing the sampled index on long chromosomes."""
@inline function _active_node(chromosome, i)
    nodes = chromosome.chromosome
    nodes isa Vector{CGPNode} && return nodes[i]
    nodes isa Vector{Union{CGPNode,ConstantNode}} && return nodes[i]
    return nodes[i]::Union{CGPNode,ConstantNode}
end

"""Resolve one connection using its source chromosome's offset and the architecture's shared input types."""
@inline function _active_source_type(genes, j, rows, input_types, row_types)
    row = genes[2j+1].value::Int
    x = genes[2j].value::Int
    chromosome = rows[row]::SingleGenome
    i = x - chromosome.starting_point
    i <= 0 && return input_types[x]  # shared inputs ignore the type gene
    i <= length(chromosome.chromosome) || return nothing  # a proposed connection can miss a shorter row
    return row_types[row]  # every node in this chromosome has y_position == row
end

"""Match all slots because even an unread argument can affect decoder method selection."""
function _active_signature(table, node, genes, rows, input_types, row_types, libraries)
    slots = length(genes) ÷ 2  # MAGE stores a function followed by connection/type pairs
    entries = table.signatures[node.y_position]
    for entry in entries
        length(entry.types) == slots || continue
        matches = true
        for j in 1:slots
            if entry.types[j] !== _active_source_type(genes, j, rows, input_types, row_types)
                matches = false
                break
            end
        end
        matches && return entry
    end
    types = Type[]
    for j in 1:slots
        t = _active_source_type(genes, j, rows, input_types, row_types)
        t === nothing && return nothing
        push!(types, t)
    end
    wrappers = (libraries[node.y_position]::Library).library
    entry = _ActiveSignature(types, copy(wrappers), fill(-2, length(wrappers)))  # populate only encountered functions
    push!(entries, entry)
    return entry
end

"""Resolve a function once per signature and recheck wrapper identity after direct replacement."""
@inline function _active_arity(entry, node, index, libraries)
    fn = (libraries[node.y_position]::Library).library[index]
    if entry.arities[index] == -2 || entry.wrappers[index] !== fn
        entry.arities[index] = _resolve_active_arity(entry.types, fn, node)
        entry.wrappers[index] = fn
    end
    return entry.arities[index]
end

"""Index a single BitVector as one row so existing single-chromosome callers keep their mask type."""
_mask_rows(mask::BitVector) = (mask,)
"""Use the per-chromosome masks directly for a multi-chromosome genome."""
_mask_rows(mask::Vector{BitVector}) = mask

"""Follow each used edge once, stopping at shared inputs and previously visited nodes."""
function _mark_active!(mask, node, table, rows, input_types, row_types, libraries)
    genes = node.node_material.material::Vector{CGPElement}
    entry = _active_signature(table, node, genes, rows, input_types, row_types, libraries)
    entry === nothing && error("Missing source for $(node.id)")
    arity = _active_arity(entry, node, genes[1].value, libraries)
    arity >= 0 || error("Cannot resolve active call at $(node.id)")
    for slot in 1:arity
        row = genes[2slot+1].value::Int
        chromosome = rows[row]::SingleGenome
        i = genes[2slot].value - chromosome.starting_point
        (i <= 0 || mask[row][i]) && continue
        source = _active_node(chromosome, i)
        source isa ConstantNode && continue  # the decoder emits no operation for constants
        mask[row][i] = true  # mark before following shared subgraphs from other outputs
        _mark_active!(mask, source, table, rows, input_types, row_types, libraries)
    end
end

"""Mark nodes reachable from all outputs in one BitVector per chromosome (a bare BitVector for one chromosome)."""
function active_node_mask(genome::UTGenome, arch::modelArchitecture, meta_library::MetaLibrary)
    rows = genome.genomes
    mask = length(rows) == 1 ? falses(length(rows[1].chromosome)) :
        [falses(length(row.chromosome)) for row in rows]
    table = _active_arities(meta_library)
    for output in genome.output_nodes
        _mark_active!(_mask_rows(mask), output, table, rows, arch.inputs_types,
            arch.chromosomes_types, meta_library.libraries)
    end
    return mask
end

"""Mutate a copy using its parent's mask and return the counts of active and neutral changes."""
function active_count_mutation!(
    child::UTGenome,
    mask::Union{BitVector,Vector{BitVector}},
    k::Integer,
    arch::modelArchitecture,
    meta_library::MetaLibrary,
    shared_inputs::SharedInput,
)
    k >= 1 || throw(ArgumentError("Expected k >= 1, got $k"))
    return _mutate_active!(child.genomes, _mask_rows(mask), k, arch.inputs_types,
        arch.chromosomes_types, meta_library.libraries, _active_arities(meta_library))
end

"""Sample by flat node index with concrete chromosome and type arrays in the draw loop."""
function _mutate_active!(rows, mask, k, input_types, row_types, libraries, table)
    length(mask) == length(rows) || throw(DimensionMismatch("Expected one mask per chromosome"))
    total = reachable = 0
    for row in eachindex(rows)
        n = length((rows[row]::SingleGenome).chromosome)
        length(mask[row]) == n || throw(DimensionMismatch("Expected one mask bit per node in row $row"))
        total += n
        reachable += count(mask[row])
    end
    target = Int(min(k, reachable))  # clamp against the parent, even if some genes are frozen
    target == 0 && return (0, 0)
    changed = target > 1 ? Vector{CGPElement}(undef, target - 1) : nothing  # the final hit needs no record
    active = neutral = 0
    for _ in 1:100_000
        i = rand(1:total)
        row = 1
        while i > length(mask[row])  # a longer chromosome gets proportionally more draws
            i -= length(mask[row])
            row += 1
        end
        node = _active_node(rows[row]::SingleGenome, i)
        node isa ConstantNode && continue  # constants have no genes
        genes = node.node_material.material::Vector{CGPElement}
        entry = _active_signature(table, node, genes, rows, input_types, row_types, libraries)
        entry === nothing && continue
        arity = _active_arity(entry, node, genes[1].value, libraries)
        arity < 0 && continue  # dormant material can have no matching method
        slot = rand(0:arity)
        gene = genes[slot == 0 ? 1 : 2slot]  # zero selects the function, even indices select connections
        (gene.is_freezed || gene.lowest_bound == gene.highest_bound) && continue
        if mask[row][i] && changed !== nothing
            repeated = false
            for j in 1:active
                repeated |= changed[j] === gene  # a second hit could undo a counted change
            end
            repeated && continue
        end
        previous = gene.value
        value = random_element_value(gene)
        while value == gene.value
            value = random_element_value(gene)  # retry this allele to preserve uniform node selection
        end
        if slot == 0
            _active_arity(entry, node, value, libraries) < 0 && continue  # function proposals keep all input types
            set_node_element_value!(gene, value)
        else
            set_node_element_value!(gene, value)
            if _active_source_type(genes, slot, rows, input_types, row_types) !== entry.types[slot]
                proposed = _active_signature(table, node, genes, rows, input_types, row_types, libraries)
                if proposed === nothing || _active_arity(proposed, node, genes[1].value, libraries) < 0
                    set_node_element_value!(gene, previous)  # discard proposals incompatible with the current function
                    continue
                end
            end
        end
        if mask[row][i]
            active += 1
            active == target && return (active, neutral)
            changed[active] = gene  # only reached when another active change is needed
        else
            neutral += 1
        end
    end
    error("Active-count mutation exhausted 100_000 draws: k=$k, target=$target, active=$active, neutral=$neutral, nodes=$total, parent_active=$reachable")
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
