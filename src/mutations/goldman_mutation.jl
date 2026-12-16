# ---------------------------------------------------------------------------
# Task-local scratch
# ---------------------------------------------------------------------------

"""Allocate scratch once per child so neutral picks can reuse the same buffers."""
_goldman_scratch() = (types=Type[], before=Int[], current=Int[], saved=Int[], genes=CGPElement[])

const _GOLDMAN_SCRATCH_KEY = :_mage_goldman_scratch
const _GoldmanScratchType = NamedTuple{
    (:types, :before, :current, :saved, :genes),
    Tuple{Vector{Type}, Vector{Int}, Vector{Int}, Vector{Int}, Vector{CGPElement}},
}

"""Return this task's reusable Goldman mutation scratch buffers, creating them on first use."""
function _task_goldman_scratch()::_GoldmanScratchType
    tls = task_local_storage()
    scratch = get(tls, _GOLDMAN_SCRATCH_KEY, nothing)
    if scratch === nothing
        scratch = _goldman_scratch()
        tls[_GOLDMAN_SCRATCH_KEY] = scratch
    end
    return scratch::_GoldmanScratchType
end

# ---------------------------------------------------------------------------
# Active material & gene inspection
# ---------------------------------------------------------------------------

"""Fallback `y_position` lookup when a chromosome is not a concrete `Vector{CGPNode}`."""
@inline function _goldman_chrom_y(chrom::AbstractVector, idx::Int)::Int
    return chrom[idx].y_position
end

"""Resolve the declared type of one `(pos, row_idx)` connection slot."""
@inline function _goldman_slot_type(genomes, inputs_types, chrom_types, pos::Int, row_idx::Int)::Type
    row = @inbounds genomes[row_idx]
    starting_point = row.starting_point
    if pos <= starting_point
        return @inbounds inputs_types[pos]
    end
    idx = pos - starting_point
    chrom = row.chromosome
    # Narrow the abstract `Vector{<:AbstractEvolvableNode}` field inline to avoid dynamic dispatch.
    y_pos = chrom isa Vector{CGPNode} ? (@inbounds chrom[idx].y_position) : _goldman_chrom_y(chrom, idx)
    return @inbounds chrom_types[y_pos]
end

"""Resolve the declared type of the 1-based connection slot `slot_idx` in `genes`."""
@inline function _goldman_slot_type_at(genes::AbstractVector, slot_idx::Int, genomes, inputs_types, chrom_types)::Type
    pos = (@inbounds genes[2 * slot_idx].value)::Int
    conn_row = (@inbounds genes[2 * slot_idx + 1].value)::Int
    return _goldman_slot_type(genomes, inputs_types, chrom_types, pos, conn_row)
end

"""Look up matched method arity via `entry`, checking only consumed slots on the `single_simple` fast path."""
@inline function _goldman_lookup_arity(
        entry::FunctionMethodsEntry,
        genes::AbstractVector,
        n_slots::Int,
        types::Vector{Type},
        genomes,
        inputs_types,
        chrom_types,
    )::Int
    # Fast path for single simple vararg methods: only read the `arity` slot types actually checked.
    if entry.single_simple
        spec = @inbounds entry.specs[1]
        arity = spec.arity
        arity > n_slots && return -1
        arity == 0 && return 0
        if arity == 1
            t1 = _goldman_slot_type_at(genes, 1, genomes, inputs_types, chrom_types)
            return _type_matches(t1, spec.arg1) ? 1 : -1
        elseif arity == 2
            t1 = _goldman_slot_type_at(genes, 1, genomes, inputs_types, chrom_types)
            _type_matches(t1, spec.arg1) || return -1
            t2 = _goldman_slot_type_at(genes, 2, genomes, inputs_types, chrom_types)
            return _type_matches(t2, spec.arg2) ? 2 : -1
        elseif arity == 3
            t1 = _goldman_slot_type_at(genes, 1, genomes, inputs_types, chrom_types)
            _type_matches(t1, spec.arg1) || return -1
            t2 = _goldman_slot_type_at(genes, 2, genomes, inputs_types, chrom_types)
            _type_matches(t2, spec.arg2) || return -1
            t3 = _goldman_slot_type_at(genes, 3, genomes, inputs_types, chrom_types)
            return _type_matches(t3, spec.arg3) ? 3 : -1
        end
    elseif n_slots == 1
        t1 = _goldman_slot_type_at(genes, 1, genomes, inputs_types, chrom_types)
        return _lookup_arity(entry, t1)
    elseif n_slots == 2
        t1 = _goldman_slot_type_at(genes, 1, genomes, inputs_types, chrom_types)
        t2 = _goldman_slot_type_at(genes, 2, genomes, inputs_types, chrom_types)
        return _lookup_arity(entry, t1, t2)
    elseif n_slots == 3
        t1 = _goldman_slot_type_at(genes, 1, genomes, inputs_types, chrom_types)
        t2 = _goldman_slot_type_at(genes, 2, genomes, inputs_types, chrom_types)
        t3 = _goldman_slot_type_at(genes, 3, genomes, inputs_types, chrom_types)
        return _lookup_arity(entry, t1, t2, t3)
    end
    empty!(types)
    for slot_idx in 1:n_slots
        push!(types, _goldman_slot_type_at(genes, slot_idx, genomes, inputs_types, chrom_types))
    end
    return _lookup_arity(entry, types)
end

"""Write the active decoded material of `node` into `material`, or return `nothing` if no method matches."""
@inline function _goldman_material_fast!(
        material::Vector{Int},
        types::Vector{Type},
        node::AbstractEvolvableNode,
        library,
        libraries,
        row_idx::Int,
        genomes,
        inputs_types,
        chrom_types,
        methods_table::Union{Nothing,MetaLibraryMethodsTable},
    )
    raw = node.node_material.material
    # Narrow the abstract `Vector{<:AbstractElement}` field to concrete `Vector{CGPElement}` inline.
    if raw isa Vector{CGPElement}
        return _goldman_material_elements!(
            material, types, raw, library, libraries, row_idx,
            genomes, inputs_types, chrom_types, methods_table,
        )
    end
    return _goldman_material_elements!(
        material, types, raw, library, libraries, row_idx,
        genomes, inputs_types, chrom_types, methods_table,
    )
end

"""Type-specialized inner helper reading `genes::AbstractVector` for `_goldman_material_fast!`."""
function _goldman_material_elements!(
        material::Vector{Int},
        types::Vector{Type},
        genes::AbstractVector,
        library,
        libraries,
        row_idx::Int,
        genomes,
        inputs_types,
        chrom_types,
        methods_table::Union{Nothing,MetaLibraryMethodsTable},
    )
    len = length(genes)
    len >= 1 && (@inbounds genes[len].element_type) == PARAMETER && error("No test for params in active material")
    n_slots = (len - 1) >> 1
    fn_gene = (genes[1].value)::Int
    wrapper = library[fn_gene]

    arity = -2
    if methods_table !== nothing && libraries !== nothing
        entry = _methods_entry(methods_table, libraries, row_idx, fn_gene, wrapper)
        arity = _goldman_lookup_arity(entry, genes, n_slots, types, genomes, inputs_types, chrom_types)
    end

    if arity == -1
        return nothing
    elseif arity == -2
        empty!(types)
        for slot_idx in 1:n_slots
            push!(types, _goldman_slot_type_at(genes, slot_idx, genomes, inputs_types, chrom_types))
        end
        fn = wrapper.fn
        signature = Tuple{types...}  # dispatch sees all slots, including trailing arguments
        hasmethod(fn, signature) || return nothing
        arity = which(fn, signature).nargs - 2  # exclude the function and trailing varargs
    end

    empty!(material)
    push!(material, fn_gene)
    for slot_idx in 1:arity
        pos = (@inbounds genes[2 * slot_idx].value)::Int
        conn_row = (@inbounds genes[2 * slot_idx + 1].value)::Int
        push!(material, pos)
        if pos > (@inbounds genomes[conn_row]).starting_point
            push!(material, conn_row)  # shared inputs omit the type in get_active_node_material
        end
    end
    return material
end

"""Write the most specific call's material into a reusable buffer, or return nothing for an invalid call."""
function _goldman_material!(material, types, node, library, genome, arch,
        methods_table::Union{Nothing,MetaLibraryMethodsTable} = nothing,
        ml::Union{Nothing,MetaLibrary} = nothing, row_idx::Int = 0)
    libraries = ml === nothing ? nothing : ml.libraries
    return _goldman_material_fast!(
        material, types, node, library, libraries, row_idx,
        genome.genomes, arch.inputs_types, arch.chromosomes_types, methods_table,
    )
end

"""Append `gene` to `genes` iff it is unfrozen and has at least two distinct allele values."""
@inline function _push_mutable_gene!(genes::AbstractVector, gene)
    if !gene.is_freezed && gene.lowest_bound < gene.highest_bound
        push!(genes, gene)
    end
    return nothing
end

"""Populate `genes` with mutable active genes from `elements`, omitting type genes on shared inputs."""
function _goldman_genes_elements!(elements::AbstractVector, genomes, material, genes::AbstractVector)
    empty!(genes)
    isempty(elements) && return genes
    _push_mutable_gene!(genes, @inbounds elements[1])
    used = 1  # the function is always the first material value
    mat_len = material === nothing ? -1 : length(material)
    len = length(elements)
    i = 2
    while i + 1 <= len
        mat_len == used && break  # without a method, allow all slots for repair
        pos_el = @inbounds elements[i]
        type_el = @inbounds elements[i + 1]
        _push_mutable_gene!(genes, pos_el)
        row = @inbounds genomes[type_el.value::Int]
        used += 1
        if (pos_el.value::Int) > row.starting_point
            _push_mutable_gene!(genes, type_el)  # only chromosome connections read a type gene
            used += 1
        end
        i += 2
    end
    return genes
end

"""Populate `genes` with mutable active genes of `node`, omitting type genes on shared inputs."""
@inline function _goldman_genes_fast(node, genomes, material, genes::Vector{CGPElement})
    elements = node.node_material.material
    # Narrow `Vector{CGPElement}` inline so the common case reuses `scratch.genes` with zero allocations.
    if elements isa Vector{CGPElement}
        return _goldman_genes_elements!(elements, genomes, material, genes)
    end
    return _goldman_genes_elements!(elements, genomes, material, AbstractElement[])
end

"""Collect mutable genes of the most specific call, omitting types ignored by shared inputs."""
function _goldman_genes(node, genome, material, genes=CGPElement[])
    return _goldman_genes_fast(node, genome.genomes, material, genes)
end

# ---------------------------------------------------------------------------
# Cascading node repair & mutation loop
# ---------------------------------------------------------------------------

"""Resample one active gene per step using pre-extracted concrete arrays until `node` changes validity/material."""
function _goldman_cascade_fast!(
        node::AbstractEvolvableNode,
        library,
        libraries,
        row_idx::Int,
        genomes,
        inputs_types,
        chrom_types,
        scratch::_GoldmanScratchType,
        methods_table::Union{Nothing,MetaLibraryMethodsTable},
    )
    elements = node.node_material.material
    fn = elements[1]
    immutable = fn.is_freezed || fn.lowest_bound >= fn.highest_bound
    if immutable
        empty!(scratch.saved)
        for gene in elements
            push!(scratch.saved, gene.value::Int)  # invalid calls can also change previously unread slots
        end
    end
    before = _goldman_material_fast!(scratch.before, scratch.types, node, library, libraries, row_idx, genomes, inputs_types, chrom_types, methods_table)
    current = before
    for step in 1:1000
        genes = _goldman_genes_fast(node, genomes, current, scratch.genes)  # dispatch can change after any draw
        isempty(genes) && return (0, false, true)  # immutable active part
        gene = rand(genes)
        old_val = gene.value::Int
        value = random_element_value(gene)
        while value == old_val
            value = random_element_value(gene)  # redraw the same gene without spending a step
        end
        set_node_element_value!(gene, value)
        current = _goldman_material_fast!(scratch.current, scratch.types, node, library, libraries, row_idx, genomes, inputs_types, chrom_types, methods_table)
        if current !== nothing && current != before
            return (step, false, false)
        end
    end
    if immutable
        for (gene, value) in zip(elements, scratch.saved)
            gene.value = value  # restore in place to preserve gene identity
        end
        @warn "Restored $(node.id) after 1000 steps because its function is immutable"
        return (1000, false, true)  # count the work but skip the restored pick
    end
    set_node_element_value!(fn, 2)  # MAGE reserves function 2 for an input-free fallback
    return (1000, true, false)
end

"""Resample one current gene per step until the node works and its decoded material changes."""
function _goldman_cascade!(node, library, genome, arch, scratch,
        methods_table::Union{Nothing,MetaLibraryMethodsTable} = nothing,
        ml::Union{Nothing,MetaLibrary} = nothing, row_idx::Int = 0)
    libraries = ml === nothing ? nothing : ml.libraries
    return _goldman_cascade_fast!(
        node, library, libraries, row_idx,
        genome.genomes, arch.inputs_types, arch.chromosomes_types,
        scratch, methods_table,
    )
end

"""Group active columns by chromosome so each represented chromosome has equal probability."""
function _goldman_active_rows(entry, genome)
    rows = [Int[] for _ in genome.genomes]
    for (row, col) in entry.positions
        push!(rows[row], col)
    end
    return findall(!isempty, rows), rows
end

"""Fallback chromosome length reader for non-`Vector{CGPNode}` chromosomes."""
@inline _goldman_chrom_length(chrom::AbstractVector)::Int = length(chrom)

"""Fallback chromosome indexer for non-`Vector{CGPNode}` chromosomes."""
@inline _goldman_pick_node(chrom::AbstractVector, col::Int) = @inbounds chrom[col]

"""Check whether `(row, col)` is in the active-node position list without tuple promotion."""
@inline function _has_active_position(positions::Vector{NTuple{2,Int32}}, row::Int, col::Int)::Bool
    # Compare as Int32 to match `positions` element type directly without widening each entry.
    row32 = row % Int32
    col32 = col % Int32
    @inbounds for i in eachindex(positions)
        entry_pos = positions[i]
        if entry_pos[1] == row32 && entry_pos[2] == col32
            return true
        end
    end
    return false
end

"""Type-specialized inner loop of `goldman_mutation!` operating on concrete genome/library vectors."""
function _goldman_loop!(
        child::UTGenome,
        k::Integer,
        target::Int,
        entry::ActiveNodeCacheEntry,
        arch::modelArchitecture,
        meta_library::MetaLibrary,
        shared_inputs::SharedInput,
        mutate_inactive::Bool,
        methods_table::MetaLibraryMethodsTable,
        scratch::_GoldmanScratchType,
        genomes,
        inputs_types,
        chrom_types,
        libraries,
    )
    active = neutral = skipped = fallbacks = steps = 0
    picks = 0
    while active < target
        if !mutate_inactive
            rows, columns = _goldman_active_rows(entry, child)
        end
        invalidate_active_nodes!(entry)  # retain positions locally, but never expose a stale valid entry on error
        positions = entry.positions
        while true
            picks += 1
            if picks > 100_000
                error("Goldman mutation exhausted 100_000 picks: k=$k, target=$target, active=$active, neutral=$neutral, skipped=$skipped, remaining active nodes=$(length(positions))")
            end
            if mutate_inactive
                row = rand(eachindex(genomes))
                chrom = (@inbounds genomes[row]).chromosome
                # Narrow `Vector{CGPNode}` inline so random pick avoids dynamic dispatch.
                if chrom isa Vector{CGPNode}
                    col = rand(Base.OneTo(length(chrom)))
                    node = @inbounds chrom[col]
                else
                    col = rand(Base.OneTo(_goldman_chrom_length(chrom)))
                    node = _goldman_pick_node(chrom, col)
                end
            else
                row = rand(rows)
                col = rand(@inbounds columns[row])
                chrom = (@inbounds genomes[row]).chromosome
                node = chrom isa Vector{CGPNode} ? (@inbounds chrom[col]) : _goldman_pick_node(chrom, col)
            end
            if node isa ConstantNode
                skipped += 1
                continue
            end
            lib = @inbounds libraries[row]
            count, fallback, skip = _goldman_cascade_fast!(
                node, lib, libraries, row, genomes, inputs_types, chrom_types,
                scratch, methods_table,
            )
            steps += count
            if skip
                skipped += 1
                continue
            end
            fallbacks += fallback
            if _has_active_position(positions, row, col)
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
    methods_table = _ensure_methods_table_synced!(meta_library)
    scratch = _task_goldman_scratch()
    try
        return _goldman_loop!(
            child, k, target, entry, arch, meta_library, shared_inputs,
            mutate_inactive, methods_table, scratch,
            child.genomes, arch.inputs_types, arch.chromosomes_types, meta_library.libraries,
        )
    finally
        # Release references to genome CGPElements and types held in task-local scratch.
        empty!(scratch.genes)
        empty!(scratch.types)
    end
end
