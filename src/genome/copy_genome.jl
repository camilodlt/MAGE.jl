"""
Fast copies of MAGE genomes.

Three layers, in this order:

1. Fast deep copy   — `fast_copy_genome`: rebuild a genome through the constructors (replaces `deepcopy`).
2. Pool storage     — `pool_copy_genome`, `copy_into!`: write a genome into storage that already exists,
                      so a generation allocates nothing.
3. Verification     — `check_genome_copy`, `check_pool_copy`: slow checks, enabled with `--check_copy`.

Why: Julia's generic `deepcopy` records every object (each node, `NodeMaterial`, `CGPElement`) in an
`IdDict`. With 20,000-node genomes it was ~80% of a generation (profile 2026-10-09: the GA copies
every tournament winner). Here the genome is rebuilt field by field instead. The result has the same
structure as `deepcopy` and shares no object with the original.

Naming convention: a leading underscore marks a helper that is not part of the API used by the runner.
"""

# =====================================================================================================
# 1. Fast deep copy
# =====================================================================================================

"""Copy a node's runtime value: immutable values are shared, anything else is deep-copied."""
function _copy_runtime_value(v)
    immutable = isbitstype(typeof(v)) || v === nothing || v isa AbstractString || v isa Symbol
    return immutable ? v : deepcopy(v)
end

# ---- elements and materials ----------------------------------------------------------------------

"""Copy one `CGPElement` (bounds, positions, freeze flag, element type and allele value)."""
function _copy_element(e::CGPElement)
    copied = CGPElement(
        e.lowest_bound, e.highest_bound, e.x_position, e.x_real_position,
        e.y_position, e.is_freezed, e.element_type
    )
    copied.value = e.value  # `value` is not a constructor argument, so it is set after construction
    return copied
end
# Unknown element type: let Julia's generic deepcopy handle it.
_copy_element(e) = deepcopy(e)

"""Copy a `NodeMaterial`: a new vector holding a copy of each of its elements."""
function _copy_material(m::NodeMaterial)
    src = m.material
    dst = similar(src)  # same eltype as the source, so the copy stays concretely typed
    @inbounds for i in eachindex(src)
        dst[i] = _copy_element(src[i])
    end
    return NodeMaterial(dst)
end

# ---- nodes ---------------------------------------------------------------------------------------

"""Give `copied` the material and id of `original` (the part shared by every node type)."""
@inline function _copy_material_and_id!(copied, original)
    copied.node_material = _copy_material(original.node_material)
    copied.id = original.id
    return copied
end

"""Copy a `CGPNode` (positions, runtime value, material and id)."""
function _copy_node(n::CGPNode)
    copied = CGPNode(_copy_runtime_value(n.value), n.x_position, n.x_real_position, n.y_position)
    return _copy_material_and_id!(copied, n)
end

"""Copy an `OutputNode` (positions, runtime value, material and id)."""
function _copy_node(n::OutputNode)
    copied = OutputNode(_copy_runtime_value(n.value), n.x_position, n.x_real_position, n.y_position)
    return _copy_material_and_id!(copied, n)
end

"""Copy a `ConstantNode`: the copy owns a new `Ref` holding the same constant."""
function _copy_node(n::ConstantNode)
    copied = ConstantNode(_copy_runtime_value(n.value[]), n.x_position, n.x_real_position, n.y_position)
    # The constructor builds the Ref from the value's own type, so a `Ref{Float64}` holding an Int value
    # would come back as `Ref{Int}`; rebuild the Ref with the original type to keep it identical.
    copied.value = typeof(n.value)(copied.value[]) # In case Ref{Any} or abstract. We remake the ref with the original type
    return _copy_material_and_id!(copied, n)
end
# Unknown node type: let Julia's generic deepcopy handle it.
_copy_node(n) = deepcopy(n)

"""Copy a vector of nodes (the chromosome of a `SingleGenome`, or the output nodes)."""
function _copy_nodes(src::Vector)
    dst = similar(src)
    @inbounds for i in eachindex(src)
        dst[i] = _copy_node(src[i])
    end
    return dst
end

# ---- genomes -------------------------------------------------------------------------------------

"""Copy one `SingleGenome` (its starting point and a copy of its chromosome)."""
_copy_single_genome(sg::SingleGenome) = SingleGenome(sg.starting_point, _copy_nodes(sg.chromosome))
# Unknown genome type: let Julia's generic deepcopy handle it.
_copy_single_genome(sg) = deepcopy(sg)

"""Fast replacement for `deepcopy(g)`: a `UTGenome` that shares no mutable object with `g`."""
function fast_copy_genome(g::UTGenome)
    genomes = similar(g.genomes)
    for i in eachindex(genomes)
        genomes[i] = _copy_single_genome(g.genomes[i])
    end
    return UTGenome(genomes, _copy_nodes(g.output_nodes))
end

# ---- making `deepcopy` use it --------------------------------------------------------------------

"""Global switch: when true, `deepcopy` of a `UTGenome` (or of a container of them) uses `fast_copy_genome`."""
const FAST_GENOME_COPY = Ref(false)

"""Turn the fast `deepcopy` of genomes on or off (the runner calls this once, from `--fast_copy`)."""
function enable_fast_genome_copy!(on::Bool = true)
    return FAST_GENOME_COPY[] = on
end

# Extend `deepcopy` for `UTGenome`, so `deepcopy` of a `Population` or any container of genomes benefits too.
# This overrides a Base method for a MAGE type, hence the global switch above.
function Base.deepcopy_internal(g::UTGenome, stackdict::IdDict)
    haskey(stackdict, g) && return stackdict[g]  # already copied in this deepcopy call (aliasing preserved)
    copied = if FAST_GENOME_COPY[]
        fast_copy_genome(g)
    else
        # `invoke` calls the generic Base method; calling `deepcopy_internal` directly would recurse into this one
        invoke(Base.deepcopy_internal, Tuple{Any, IdDict}, g, stackdict)
    end
    stackdict[g] = copied
    return copied
end

# =====================================================================================================
# 2. Pool storage: copy into genomes that already exist
# =====================================================================================================
# A pool is a vector of genomes the runner allocates once and then overwrites every generation with
# `copy_into!`. A pool genome owns all its nodes, materials, elements and constant `Ref`s, so
# overwriting one never touches another genome.

"""Erase the runtime values of a genome: `nothing` everywhere, except constant nodes (their value is the constant)."""
function reset_pool_runtime!(g)
    for sg in g.genomes, node in sg.chromosome
        node isa ConstantNode || (node.value = nothing)
    end
    for node in g.output_nodes
        node.value = nothing
    end
    return g
end

"""
Create a new pool genome from `g`: a fast copy with its runtime values erased.

With `constants=true` the chromosome vectors are widened to also hold `ConstantNode`s, so a later
`copy_into!` can write `ConstantNode`s into a pool slot without reallocating it.
"""
function pool_copy_genome(g; constants = false)
    copied = fast_copy_genome(g)
    if constants
        for (i, sg) in enumerate(copied.genomes)
            widened = Vector{Union{ConstantNode, eltype(sg.chromosome)}}(sg.chromosome)
            copied.genomes[i] = SingleGenome(sg.starting_point, widened)
        end
    end
    return reset_pool_runtime!(copied)
end

# ---- in-place copy of the pieces -----------------------------------------------------------------

"""
Overwrite the constant held by `dst` with the one held by `src`.

Same `Ref` type: write into the existing `Ref`. Different type: replace the node's `Ref`
(the node itself is kept, so the only allocation is the new `Ref`).
"""
function _copy_constant_ref!(node, dst::D, src::S) where {D <: Ref, S <: Ref}
    if D === S
        dst[] = _copy_runtime_value(src[])
    else
        node.value = S(_copy_runtime_value(src[]))
    end
    return nothing
end

"""
Overwrite the elements of `dm` with those of `sm`, field by field, without allocating.

If the lengths differ, `dm` cannot be reused: the node gets a fresh copy of the source material.
The type parameters make this a function barrier: the loop compiles for concrete element types.
"""
function _copy_into_material!(node, dm::Vector{D}, sm::Vector{S}) where {D, S}
    if length(dm) != length(sm)
        node.node_material = _copy_material(NodeMaterial(sm))
        return nothing
    end
    @inbounds for i in eachindex(sm)  # safe: the lengths were checked equal above
        d, s = dm[i], sm[i]
        # Every field of `CGPElement` is listed by hand: this avoids the cost of generic field access.
        # `test/genome/test_copy_genome.jl` asserts the field list, so it fails if MAGE adds a field.
        d.lowest_bound = s.lowest_bound
        d.highest_bound = s.highest_bound
        d.x_position = s.x_position
        d.x_real_position = s.x_real_position
        d.y_position = s.y_position
        d.is_freezed = s.is_freezed
        d.element_type = s.element_type
        d.value = s.value
    end
    return nothing
end

"""Overwrite a `CGPNode` or `OutputNode` with the genotype of `src`, resetting its runtime value."""
@inline function _copy_into_node!(dst::N, src::N) where {N <: Union{CGPNode, OutputNode}}
    dst.x_position = src.x_position
    dst.x_real_position = src.x_real_position
    dst.y_position = src.y_position
    # Guard pointer fields so identical pool slots skip GC write barriers.
    dst.id !== src.id && (dst.id = src.id)
    dst.value !== nothing && (dst.value = nothing)  # runtime values belong to the previous owner of this slot
    dst_material = dst.node_material.material
    src_material = src.node_material.material
    # Narrow the abstract `Vector{<:AbstractElement}` field to the common concrete type
    # so `_copy_into_material!` dispatches statically on the hot path.
    if dst_material isa Vector{CGPElement} && src_material isa Vector{CGPElement}
        _copy_into_material!(dst, dst_material, src_material)
    else
        _copy_into_material!(dst, dst_material, src_material)
    end
    return dst
end

"""Generic fallback to overwrite `dst` with `src`, preserving `ConstantNode` values."""
function _copy_into_node!(dst, src)
    dst.x_position = src.x_position
    dst.x_real_position = src.x_real_position
    dst.y_position = src.y_position
    dst.id = src.id
    if src isa ConstantNode
        _copy_constant_ref!(dst, dst.value, src.value)  # the constant is part of the genotype
    else
        dst.value = nothing  # runtime values belong to the previous owner of this slot
    end
    _copy_into_material!(dst, dst.node_material.material, src.node_material.material)
    return dst
end

"""Overwrite each node of `dst` with the matching node of `src` (both vectors have the same length)."""
function _copy_into_nodes!(dst::Vector{D}, src::Vector{S}) where {D, S}
    # When both vectors share the same concrete node type (e.g. Vector{CGPNode}),
    # skip per-element runtime `typeof` checks and dispatch `_copy_into_node!` statically.
    if D === S && isconcretetype(D)
        @inbounds for i in eachindex(src)
            _copy_into_node!(dst[i], src[i])
        end
        return nothing
    end
    @inbounds for i in eachindex(src)
        dst_node, src_node = dst[i], src[i]
        if typeof(dst_node) === typeof(src_node)
            _copy_into_node!(dst_node, src_node)
        else
            # The slot holds another node type (e.g. a CGPNode where a ConstantNode is needed): replace it.
            dst[i] = _copy_node(src_node)
            src_node isa ConstantNode || (dst[i].value = nothing)
        end
    end
    return nothing
end

"""Overwrite each `SingleGenome` of `dst` with the matching one of `src`."""
function _copy_into_genomes!(dst::Vector{D}, src::Vector{S}) where {D, S}
    for i in eachindex(src)
        dst_genome, src_genome = dst[i], src[i]
        if dst_genome.starting_point != src_genome.starting_point
            # `starting_point` is immutable: build a new SingleGenome around the same chromosome vector
            dst[i] = SingleGenome(src_genome.starting_point, dst_genome.chromosome)
        end
        _copy_into_nodes!(dst_genome.chromosome, src_genome.chromosome)
    end
    return nothing
end

# ---- in-place copy of a whole genome -------------------------------------------------------------

"""True if every chromosome of `dst` can receive the one of `src`: same length, and `src`'s nodes fit `dst`'s node type."""
function _compatible_genomes(dst::Vector{D}, src::Vector{S}) where {D, S}
    for i in eachindex(src)
        _compatible_nodes(dst[i].chromosome, src[i].chromosome) || return false
    end
    return true
end

"""True if `src` has as many nodes as `dst` and each of them can be stored in a `dst` vector."""
function _compatible_nodes(dst::Vector{D}, src::Vector{S}) where {D, S}
    return length(dst) == length(src) && (S <: D || all(n -> n isa D, src))
end

"""
Overwrite the genotype of `dst` with that of `src` and reset the runtime values. Returns the genome to keep.

Normally returns `dst` itself, modified in place without allocation. If the shapes differ it cannot
reuse `dst` and returns a new genome instead, so always use the return value:
`pool[i] = copy_into!(pool[i], src)`.
"""
function copy_into!(dst::UTGenome, src::UTGenome)
    same_shape = length(dst.genomes) == length(src.genomes) &&
        length(dst.output_nodes) == length(src.output_nodes) &&
        _compatible_genomes(dst.genomes, src.genomes)
    same_shape || return reset_pool_runtime!(fast_copy_genome(src))  # slow path: allocates a whole genome
    _copy_into_genomes!(dst.genomes, src.genomes)
    _copy_into_nodes!(dst.output_nodes, src.output_nodes)
    return dst
end

# =====================================================================================================
# 3. Verification (`--check_copy`): slow, for tests and debugging only
# =====================================================================================================

"""Collect in `seen` every mutable object reachable from `x`, by identity. Returns `seen`."""
function _mutable_objects!(seen::IdDict{Any, Nothing}, x)
    # Nothing to collect inside immutable leaves, and types/modules are shared by design.
    (isbitstype(typeof(x)) || x isa Module || x isa DataType || x isa AbstractString || x isa Symbol) && return seen
    if ismutable(x)
        haskey(seen, x) && return seen  # already visited (also stops cycles)
        seen[x] = nothing
    end
    if x isa AbstractArray
        for i in eachindex(x)
            isassigned(x, i) && _mutable_objects!(seen, x[i])  # arrays may hold undefined slots
        end
    elseif x isa Base.RefValue
        isassigned(x) && _mutable_objects!(seen, x[])
    else
        for field in fieldnames(typeof(x))
            isdefined(x, field) && _mutable_objects!(seen, getfield(x, field))
        end
    end
    return seen
end

"""True if `a` and `b` have the same types and the same values (positions, bounds, alleles, constants, runtime values)."""
function _same(a, b)
    typeof(a) === typeof(b) || return false
    # Leaves are compared with `isequal`, which treats NaN as equal to NaN (`==` does not).
    (isbitstype(typeof(a)) || a isa AbstractString || a isa Symbol || a === nothing) && return isequal(a, b)
    if a isa AbstractArray
        size(a) == size(b) || return false
        return all(eachindex(a)) do i
            isassigned(a, i) == isassigned(b, i) && (!isassigned(a, i) || _same(a[i], b[i]))
        end
    end
    a isa Base.RefValue && return _same(a[], b[])
    return all(fieldnames(typeof(a))) do field
        isdefined(a, field) == isdefined(b, field) && (!isdefined(a, field) || _same(getfield(a, field), getfield(b, field)))
    end
end

"""
    check_genome_copy(g) -> nothing

Error unless the fast copy of `g`:
1. equals Julia's generic deepcopy field by field,
2. shares no mutable object with `g`,
3. has as many distinct mutable objects as the generic copy (so aliasing inside `g` is preserved).
"""
function check_genome_copy(g::UTGenome)
    fast = fast_copy_genome(g)
    # `invoke` forces the generic deepcopy, even when the fast one is switched on
    slow = invoke(Base.deepcopy_internal, Tuple{Any, IdDict}, g, IdDict())
    _same(fast, slow) || error("fast genome copy differs from deepcopy")

    original_objects = _mutable_objects!(IdDict{Any, Nothing}(), g)
    fast_objects = _mutable_objects!(IdDict{Any, Nothing}(), fast)
    any(o -> haskey(original_objects, o), keys(fast_objects)) &&
        error("fast genome copy shares a mutable object with the original")

    n_slow = length(_mutable_objects!(IdDict{Any, Nothing}(), slow))
    length(fast_objects) == n_slow ||
        error("fast genome copy has $(length(fast_objects)) mutable objects, deepcopy $n_slow")
    return nothing
end

"""
    check_pool_copy(dst, src, source_objects, expected) -> nothing

Error unless the pool genome `dst`, just filled from `src`, equals `expected` (a plain copy of `src`)
and shares no mutable object with `source_objects` (the pool's previous contents, see `_mutable_objects!`).
"""
function check_pool_copy(dst, src, source_objects, expected)
    reset_pool_runtime!(expected)  # a pool genome has no runtime values
    for i in eachindex(dst.genomes)
        d, e = dst.genomes[i], expected.genomes[i]
        d.starting_point == e.starting_point || error("pool starting point mismatch")
        length(d.chromosome) == length(e.chromosome) || error("pool chromosome size mismatch")
        # Compared node by node: a pool chromosome may deliberately have a wider container eltype
        # (`pool_copy_genome(...; constants=true)`), so comparing the vectors themselves would fail.
        all(_same(a, b) for (a, b) in zip(d.chromosome, e.chromosome)) || error("pool node mismatch")
    end
    _same(dst.output_nodes, expected.output_nodes) || error("pool output mismatch")

    dst_objects = _mutable_objects!(IdDict{Any, Nothing}(), dst)
    any(o -> haskey(source_objects, o), keys(dst_objects)) && error("pool copy shares mutable source storage")
    check_genome_copy(src)  # the source must also still copy correctly
    return nothing
end
