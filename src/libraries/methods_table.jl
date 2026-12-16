# Per-library method signature & return-type table stored on MetaLibrary.
#
# Built from each function's real Julia methods (no m^s type permutations and no
# "-1" negative entries stored). Speeds up decode, Goldman mutation, and
# TypedEvaluator type proving while staying exact under Julia dispatch rules and
# incrementally syncing whenever library_decode_version() changes.

"""
    MethodSpec

Compiled summary of one method of a library callable.
When `is_simple` is true, matching is just `t_i === arg_i || t_i <: arg_i` for
`i in 1:arity` (zero allocations, no `Tuple{...}` construction, no `which`).
When `is_simple` is false (e.g., coupled `where` type variables like `f(T, T)`
or typed varargs), matching checks `Tuple{fn_type, types...} <: sig`.
"""
struct MethodSpec
    arity::Int
    exact_arity::Bool
    is_simple::Bool
    arg1::Any
    arg2::Any
    arg3::Any
    extra_args::Vector{Any}
    sig::Any
end

"""One cached concrete return-type inference result for a `FunctionWrapper`."""
struct ReturnTypeCacheEntry
    nargs::Int
    t1::Any
    t2::Any
    t3::Any
    extra::Vector{Any}
    return_type::Any
end

"""
    FunctionMethodsEntry

Method specs and cached return types for one `FunctionWrapper` in a `Library`.
`return_types` is replaced atomically under `lock` on misses so reads are
lock-free and thread-safe.
"""
mutable struct FunctionMethodsEntry
    wrapper::FunctionWrapper
    fn::Any
    fn_type::Type
    caster::Any
    fallback::Any
    has_mutable_sig::Bool
    callable_sig_key::Any
    specs::Vector{MethodSpec}
    single_simple::Bool
    has_incomparable::Bool
    use_fallback::Bool
    fallback_return_type::Any
    return_types::Vector{ReturnTypeCacheEntry}
    lock::ReentrantLock
end

"""Method table for one `Library`, indexed by function gene index `1:length(lib)`."""
mutable struct LibraryMethodsTable
    entries::Vector{FunctionMethodsEntry}
end

"""Per-`MetaLibrary` collection of `LibraryMethodsTable`s synced to `library_decode_version()`."""
mutable struct MetaLibraryMethodsTable
    version::UInt
    libraries::Vector{LibraryMethodsTable}
    by_wrapper::IdDict{FunctionWrapper, FunctionMethodsEntry}
    lock::ReentrantLock
end

# ---------------------------------------------------------------------------
# Callable hooks (specialized for ADFSlotFunction, ModularFunction, SourceBackedFunction)
# ---------------------------------------------------------------------------

"""Snapshot key for mutable callables whose signature can change in place."""
_callable_signature_key(::Any) = nothing

"""True if a callable's signature can change in place while keeping the same object identity."""
_has_mutable_callable_signature(::Any)::Bool = false

"""Type used in slot 1 of `Tuple{fn_type, args...} <: spec.sig` during dispatch checks."""
_dispatch_fn_type(fn)::Type = typeof(fn)

"""Infer the return type of `fn` (with optional `caster`) on concrete `input_types`."""
function _callable_return_type(fn, caster, input_types::Tuple)
    returned = Core.Compiler.return_type(fn, Tuple{input_types...})
    if caster === nothing
        return returned
    end
    if !isconcretetype(returned)
        return returned
    end
    return Core.Compiler.return_type(caster, Tuple{returned})
end

# ---------------------------------------------------------------------------
# Method signature extraction & specificity ordering
# ---------------------------------------------------------------------------

"""Collect all free `TypeVar`s referenced anywhere inside a type expression `expr`."""
function _collect_tvars!(seen::Vector{TypeVar}, expr)
    if expr isa TypeVar
        any(v -> v === expr, seen) || push!(seen, expr)
    elseif expr isa UnionAll
        # Bounds belong to the enclosing scope; `expr.var` itself is bound inside `expr.body`.
        _collect_tvars!(seen, expr.var.lb)
        _collect_tvars!(seen, expr.var.ub)
        inner = TypeVar[]
        _collect_tvars!(inner, expr.body)
        for tvar in inner
            tvar === expr.var && continue
            any(u -> u === tvar, seen) || push!(seen, tvar)
        end
    elseif expr isa Union
        _collect_tvars!(seen, expr.a)
        _collect_tvars!(seen, expr.b)
    elseif expr isa DataType
        for param in expr.parameters
            _collect_tvars!(seen, param)
        end
    elseif expr isa Core.TypeofVararg
        isdefined(expr, :T) && _collect_tvars!(seen, expr.T)
        isdefined(expr, :N) && _collect_tvars!(seen, expr.N)
    end
    return seen
end

"""Peel outer `UnionAll` wrappers from `sig`, returning `(outer_to_inner_tvars, inner_body)`."""
function _peel_unionall_tvars(sig)
    # Preserve outermost-to-innermost order so per-slot UnionAlls can be rebuilt in exact reverse.
    method_tvars = TypeVar[]
    body = sig
    while body isa UnionAll
        push!(method_tvars, body.var)
        body = body.body
    end
    return (method_tvars, body)
end

"""Collect all `method_tvars` used by `slot_type`, transitively closed under their bounds."""
function _collect_slot_tvars(slot_type, method_tvars::Vector{TypeVar})::Vector{TypeVar}
    slot_tvars = TypeVar[]
    _collect_tvars!(slot_tvars, slot_type)
    # Transitively close under bounds (e.g. `where {T<:Real, S<:AbstractVector{T}}`:
    # a slot referencing S implicitly depends on T).
    changed = true
    while changed
        changed = false
        for tvar in copy(slot_tvars)
            for bound in (tvar.lb, tvar.ub)
                bound_tvars = TypeVar[]
                _collect_tvars!(bound_tvars, bound)
                for dep in bound_tvars
                    if any(t -> t === dep, method_tvars) && !any(t -> t === dep, slot_tvars)
                        push!(slot_tvars, dep)
                        changed = true
                    end
                end
            end
        end
    end
    return slot_tvars
end

"""Return true iff every method-level `TypeVar` belongs exclusively to one fixed argument slot."""
function _has_uncoupled_slot_tvars(
        method_tvars::Vector{TypeVar},
        slot0_tvars::Vector{TypeVar},
        vararg_tvars::Vector{TypeVar},
        per_slot_tvars::Vector{Vector{TypeVar}},
    )::Bool
    for tvar in method_tvars
        if any(v -> v === tvar, slot0_tvars) || any(v -> v === tvar, vararg_tvars)
            return false
        end
        uses = 0
        for slot_tvars in per_slot_tvars
            any(v -> v === tvar, slot_tvars) && (uses += 1)
        end
        uses == 1 || return false
    end
    return true
end

"""Re-wrap each fixed parameter with only the `UnionAll` type variables owned by that slot."""
function _wrap_slot_types(
        fixed_params,
        method_tvars::Vector{TypeVar},
        per_slot_tvars::Vector{Vector{TypeVar}},
    )::Vector{Any}
    arity = length(fixed_params)
    arg_types = Vector{Any}(undef, arity)
    for i in 1:arity
        slot_type = fixed_params[i]
        slot_tvars = per_slot_tvars[i]
        if !isempty(slot_tvars)
            # Re-wrap innermost-first (reverse of peeling order) to keep bound references valid.
            for tvar in Iterators.reverse(method_tvars)
                if any(v -> v === tvar, slot_tvars)
                    slot_type = UnionAll(tvar, slot_type)
                end
            end
        end
        arg_types[i] = slot_type
    end
    return arg_types
end

"""Construct a `MethodSpec`, storing the first three argument patterns inline."""
function _make_method_spec(arity::Int, exact_arity::Bool, is_simple::Bool, arg_types::Vector{Any}, sig)
    arg1 = length(arg_types) >= 1 ? arg_types[1] : nothing
    arg2 = length(arg_types) >= 2 ? arg_types[2] : nothing
    arg3 = length(arg_types) >= 3 ? arg_types[3] : nothing
    extra = length(arg_types) > 3 ? arg_types[4:end] : Any[]
    return MethodSpec(arity, exact_arity, is_simple, arg1, arg2, arg3, extra, sig)
end

"""Compile one Julia `Method` into a `MethodSpec`, or return `nothing` to defer to `which`."""
function _method_spec_from_julia_method(method::Method)::Union{Nothing,MethodSpec}
    method_tvars, body = _peel_unionall_tvars(method.sig)
    (body isa DataType && body <: Tuple && length(body.parameters) >= 1) || return nothing

    params = body.parameters
    last_param = params[end]
    # MAGE decode computes `n_used = method.nargs - 2` assuming a trailing varargs slot.
    # Defer non-vararg methods (rare/manual) to exact Julia `which`/`hasmethod`.
    (last_param isa Core.TypeofVararg) || return nothing

    fixed_params = params[2:end-1]
    arity = length(fixed_params)
    arity == method.nargs - 2 || return nothing
    exact_arity = false

    # Typed or bounded Vararg (e.g. `Vararg{Float64}` or `Vararg{Any,2}`) requires
    # checking trailing arguments via full signature subtyping.
    vararg_is_untyped = !isdefined(last_param, :N) && (!isdefined(last_param, :T) || last_param.T === Any)
    if !vararg_is_untyped
        return _make_method_spec(arity, exact_arity, false, Any[], method.sig)
    end

    slot0_tvars = _collect_tvars!(TypeVar[], params[1])
    vararg_tvars = _collect_tvars!(TypeVar[], last_param)
    per_slot_tvars = Vector{Vector{TypeVar}}(undef, arity)
    for i in 1:arity
        per_slot_tvars[i] = _collect_slot_tvars(fixed_params[i], method_tvars)
    end

    if !_has_uncoupled_slot_tvars(method_tvars, slot0_tvars, vararg_tvars, per_slot_tvars)
        return _make_method_spec(arity, exact_arity, false, Any[], method.sig)
    end

    arg_types = _wrap_slot_types(fixed_params, method_tvars, per_slot_tvars)
    return _make_method_spec(arity, exact_arity, true, arg_types, method.sig)
end

"""
Topologically sort `specs` most-specific-first using `Base.morespecific`.
Returns `(sorted_specs, has_incomparable)`, or `nothing` if a cycle or mutual
specificity prevents a safe linear order (caller defers to Julia's `which`).
"""
function _order_specs_by_specificity(specs::Vector{MethodSpec})
    n_specs = length(specs)
    n_specs <= 1 && return (specs, false)

    # Edge i -> j means specs[i] is strictly more specific than specs[j].
    # Overlapping incomparable pairs flag `has_incomparable` so runtime lookup
    # verifies there is a unique most-specific match or defers to Julia's `which`.
    strictly_more = falses(n_specs, n_specs)
    has_incomparable = false
    for i in 1:n_specs
        for j in (i + 1):n_specs
            i_more_specific = Base.morespecific(specs[i].sig, specs[j].sig)
            j_more_specific = Base.morespecific(specs[j].sig, specs[i].sig)
            if i_more_specific && !j_more_specific
                strictly_more[i, j] = true
            elseif j_more_specific && !i_more_specific
                strictly_more[j, i] = true
            elseif i_more_specific && j_more_specific
                # Mutually more specific methods cannot be ordered safely; defer to `which`.
                return nothing
            elseif typeintersect(specs[i].sig, specs[j].sig) !== Union{}
                has_incomparable = true
            end
        end
    end

    # Kahn's topological sort places most-specific methods first.
    in_degree = [count(i -> strictly_more[i, j], 1:n_specs) for j in 1:n_specs]
    placed = falses(n_specs)
    order = Int[]
    sizehint!(order, n_specs)
    for _ in 1:n_specs
        picked = 0
        for i in 1:n_specs
            if !placed[i] && in_degree[i] == 0
                picked = i
                break
            end
        end
        picked == 0 && break
        placed[picked] = true
        push!(order, picked)
        for j in 1:n_specs
            strictly_more[picked, j] && (in_degree[j] -= 1)
        end
    end
    # A cycle in `Base.morespecific` prevents a valid linear order; defer to `which`.
    length(order) == n_specs || return nothing
    return (specs[order], has_incomparable)
end

"""
    _method_specs_for_callable(fn) -> Union{Nothing, Tuple{Vector{MethodSpec}, Bool}}

Return `(sorted_specs, has_incomparable)` for `fn`, or `nothing` if dispatch
should fall back to Julia's `which`/`hasmethod`.
"""
_method_specs_for_callable(::Any) = nothing

function _method_specs_for_callable(fn::Function)
    julia_methods = collect(methods(fn))
    n_methods = length(julia_methods)
    n_methods == 0 && return (MethodSpec[], false)

    specs = Vector{MethodSpec}(undef, n_methods)
    for i in 1:n_methods
        spec = _method_spec_from_julia_method(julia_methods[i])
        spec === nothing && return nothing
        specs[i] = spec
    end

    return _order_specs_by_specificity(specs)
end

# ---------------------------------------------------------------------------
# Building & incremental syncing
# ---------------------------------------------------------------------------

"""Build the method-dispatch and return-type cache entry for one `FunctionWrapper`."""
function _build_function_methods_entry(wrapper::FunctionWrapper)::FunctionMethodsEntry
    fn = wrapper.fn
    fn_type = _dispatch_fn_type(fn)
    parsed = _method_specs_for_callable(fn)
    fallback_return_type = Core.Compiler.return_type(wrapper.fallback, Tuple{})
    has_mutable_sig = _has_mutable_callable_signature(fn)
    sig_key = has_mutable_sig ? _callable_signature_key(fn) : nothing
    if parsed === nothing
        return FunctionMethodsEntry(
            wrapper, fn, fn_type, wrapper.caster, wrapper.fallback, has_mutable_sig, sig_key,
            MethodSpec[], false, false, true,
            fallback_return_type, ReturnTypeCacheEntry[], ReentrantLock(),
        )
    end
    specs, has_incomparable = parsed
    single_simple = length(specs) == 1 && specs[1].is_simple && !specs[1].exact_arity
    return FunctionMethodsEntry(
        wrapper, fn, fn_type, wrapper.caster, wrapper.fallback, has_mutable_sig, sig_key,
        specs, single_simple, has_incomparable, false,
        fallback_return_type, ReturnTypeCacheEntry[], ReentrantLock(),
    )
end

"""Build a `LibraryMethodsTable` for every function currently in `lib`."""
function _build_library_methods_table(lib)::LibraryMethodsTable
    n_entries = length(lib)
    entries = Vector{FunctionMethodsEntry}(undef, n_entries)
    for i in 1:n_entries
        entries[i] = _build_function_methods_entry(lib[i])
    end
    return LibraryMethodsTable(entries)
end

"""Build a `MetaLibraryMethodsTable` and its `by_wrapper` index for `libs`."""
function _build_meta_methods_table(libs::AbstractVector)::MetaLibraryMethodsTable
    version = library_decode_version()
    lib_tables = LibraryMethodsTable[_build_library_methods_table(lib) for lib in libs]
    by_wrapper = _build_wrapper_index(lib_tables)
    return MetaLibraryMethodsTable(version, lib_tables, by_wrapper, ReentrantLock())
end

"""Build a fresh wrapper-identity lookup map across all library method tables."""
function _build_wrapper_index(lib_tables::Vector{LibraryMethodsTable})::IdDict{FunctionWrapper, FunctionMethodsEntry}
    by_wrapper = IdDict{FunctionWrapper, FunctionMethodsEntry}()
    for lib_table in lib_tables
        for entry in lib_table.entries
            by_wrapper[entry.wrapper] = entry
        end
    end
    return by_wrapper
end

"""Return true iff `entry` still matches `wrapper`'s identity, fields, and mutable callable signature."""
# `@nospecialize` avoids compiling per-callable specializations on the lookup hot path.
@inline function _entry_matches_wrapper(entry::FunctionMethodsEntry, @nospecialize(wrapper::FunctionWrapper))::Bool
    return entry.wrapper === wrapper &&
           entry.fn === wrapper.fn &&
           entry.caster === wrapper.caster &&
           entry.fallback === wrapper.fallback &&
           (!entry.has_mutable_sig || entry.callable_sig_key == _callable_signature_key(wrapper.fn))
end

"""Return a new `Vector{LibraryMethodsTable}` of length `target_len` preserving existing tables (copy-on-write)."""
function _resize_library_tables(old_tables::Vector{LibraryMethodsTable}, target_len::Int)::Vector{LibraryMethodsTable}
    # Allocate a fresh vector rather than `resize!` in place so lock-free concurrent readers
    # holding `old_tables` never observe an in-flight resize or uninitialized slots.
    new_tables = Vector{LibraryMethodsTable}(undef, target_len)
    common = min(length(old_tables), target_len)
    for i in 1:common
        new_tables[i] = old_tables[i]
    end
    for i in (common + 1):target_len
        new_tables[i] = LibraryMethodsTable(FunctionMethodsEntry[])
    end
    return new_tables
end

"""Sync one `LibraryMethodsTable` against `lib` via copy-on-write replacement; returns `true` if changed."""
function _sync_library_table!(lib_table::LibraryMethodsTable, lib)::Bool
    old_entries = lib_table.entries
    old_n = length(old_entries)
    new_n = length(lib)
    changed = (old_n != new_n)
    if !changed
        for i in 1:new_n
            if !_entry_matches_wrapper(old_entries[i], lib[i])
                changed = true
                break
            end
        end
    end
    changed || return false

    # Publish a fully initialized vector so lock-free readers always see a consistent snapshot.
    new_entries = Vector{FunctionMethodsEntry}(undef, new_n)
    common = min(old_n, new_n)
    for i in 1:common
        wrapper = lib[i]
        new_entries[i] = _entry_matches_wrapper(old_entries[i], wrapper) ?
            old_entries[i] : _build_function_methods_entry(wrapper)
    end
    for i in (common + 1):new_n
        new_entries[i] = _build_function_methods_entry(lib[i])
    end
    lib_table.entries = new_entries
    return true
end

"""
Incrementally sync `methods_table` with `libs` after `library_decode_version()` changed.
Unchanged function entries (and their cached return types) are preserved; updated
vectors and maps are published atomically under `methods_table.lock` so lock-free
readers never observe partially resized or uninitialized storage.
"""
function _sync_meta_methods_table!(methods_table::MetaLibraryMethodsTable, libs::AbstractVector)::MetaLibraryMethodsTable
    lock(methods_table.lock) do
        version = library_decode_version()
        methods_table.version == version && return methods_table

        n_libs = length(libs)
        old_tables = methods_table.libraries
        any_changed = (length(old_tables) != n_libs)
        lib_tables = any_changed ? _resize_library_tables(old_tables, n_libs) : old_tables

        for (lib_idx, lib) in enumerate(libs)
            if _sync_library_table!(lib_tables[lib_idx], lib)
                any_changed = true
            end
        end

        if lib_tables !== old_tables
            methods_table.libraries = lib_tables
        end
        if any_changed
            methods_table.by_wrapper = _build_wrapper_index(lib_tables)
        end

        methods_table.version = version
        return methods_table
    end
end

"""
Fallback path when a library was edited directly without calling
`bump_library_decode_version!()`. Rebuilds only the mismatched/missing entry
using copy-on-write replacement for thread safety.
"""
function _resync_entry!(methods_table::MetaLibraryMethodsTable, libs::AbstractVector,
        type_idx::Int, fn_gene::Int, @nospecialize(wrapper::FunctionWrapper))::FunctionMethodsEntry
    return lock(methods_table.lock) do
        n_libs = length(libs)
        lib_tables = methods_table.libraries
        if length(lib_tables) < n_libs
            lib_tables = _resize_library_tables(lib_tables, n_libs)
            methods_table.libraries = lib_tables
        end
        lib = libs[type_idx]
        lib_table = lib_tables[type_idx]
        old_entries = lib_table.entries
        old_n = length(old_entries)
        new_n = length(lib)
        # Re-check under lock in case another task already refreshed this slot.
        if old_n == new_n && 1 <= fn_gene <= old_n && _entry_matches_wrapper(old_entries[fn_gene], wrapper)
            return old_entries[fn_gene]
        end
        # Copy-on-write replacement: readers on other tasks never observe a mutating vector.
        new_entries = Vector{FunctionMethodsEntry}(undef, new_n)
        common = min(old_n, new_n)
        for i in 1:common
            new_entries[i] = old_entries[i]
        end
        for i in (common + 1):new_n
            new_entries[i] = _build_function_methods_entry(lib[i])
        end
        entry = new_entries[fn_gene]
        if !_entry_matches_wrapper(entry, wrapper)
            entry = _build_function_methods_entry(wrapper)
            new_entries[fn_gene] = entry
        end
        lib_table.entries = new_entries
        methods_table.by_wrapper = _build_wrapper_index(lib_tables)
        return entry
    end
end

"""Fetch the up-to-date `FunctionMethodsEntry` for `(type_idx, fn_gene)` (lock-free on hit)."""
@inline function _methods_entry(methods_table::MetaLibraryMethodsTable, libs::AbstractVector,
        type_idx::Int, fn_gene::Int, @nospecialize(wrapper::FunctionWrapper))::FunctionMethodsEntry
    lib_tables = methods_table.libraries
    if 1 <= type_idx <= length(lib_tables)
        entries = @inbounds lib_tables[type_idx].entries
        if 1 <= fn_gene <= length(entries)
            entry = @inbounds entries[fn_gene]
            if _entry_matches_wrapper(entry, wrapper)
                return entry
            end
        end
    end
    return _resync_entry!(methods_table, libs, type_idx, fn_gene, wrapper)
end

# ---------------------------------------------------------------------------
# Fast arity lookup
# ---------------------------------------------------------------------------
# Returns:
#   >= 0 : exact arity (nargs - 2) of the most specific matching method
#   -1   : no matching method
#   -2   : defer to Julia `which`/`hasmethod` (unknown callable or potential ambiguity)

"""Fast subtype check that short-circuits exact type identity before calling `<:`."""
# `@nospecialize` avoids generating specialized methods for every concrete `Type` pair.
@inline _type_matches(@nospecialize(actual_type::Type), @nospecialize(expected))::Bool =
    (actual_type === expected) || (actual_type <: expected)

"""Read the `i`th expected argument pattern of a simple `MethodSpec`."""
@inline function _spec_arg(spec::MethodSpec, i::Int)
    i == 1 && return spec.arg1
    i == 2 && return spec.arg2
    i == 3 && return spec.arg3
    return spec.extra_args[i - 3]
end

"""Check whether `spec` accepts 1 argument of type `t1`."""
@inline function _spec_matches_1(spec::MethodSpec, fn_type::Type, t1::Type)::Bool
    arity = spec.arity
    if spec.exact_arity ? (arity != 1) : (arity > 1)
        return false
    end
    if spec.is_simple
        arity == 0 && return true
        return _type_matches(t1, spec.arg1)
    end
    return Tuple{fn_type, t1} <: spec.sig
end

"""Check whether `spec` accepts 2 arguments of types `(t1, t2)`."""
@inline function _spec_matches_2(spec::MethodSpec, fn_type::Type, t1::Type, t2::Type)::Bool
    arity = spec.arity
    if spec.exact_arity ? (arity != 2) : (arity > 2)
        return false
    end
    if spec.is_simple
        arity == 0 && return true
        arity == 1 && return _type_matches(t1, spec.arg1)
        return _type_matches(t1, spec.arg1) && _type_matches(t2, spec.arg2)
    end
    return Tuple{fn_type, t1, t2} <: spec.sig
end

"""Check whether `spec` accepts 3 arguments of types `(t1, t2, t3)`."""
@inline function _spec_matches_3(spec::MethodSpec, fn_type::Type, t1::Type, t2::Type, t3::Type)::Bool
    arity = spec.arity
    if spec.exact_arity ? (arity != 3) : (arity > 3)
        return false
    end
    if spec.is_simple
        arity == 0 && return true
        arity == 1 && return _type_matches(t1, spec.arg1)
        arity == 2 && return _type_matches(t1, spec.arg1) && _type_matches(t2, spec.arg2)
        return _type_matches(t1, spec.arg1) && _type_matches(t2, spec.arg2) && _type_matches(t3, spec.arg3)
    end
    return Tuple{fn_type, t1, t2, t3} <: spec.sig
end

"""Check whether `spec` accepts `n_args` arguments whose types are stored in `types`."""
function _spec_matches_vec(spec::MethodSpec, fn_type::Type, types::AbstractVector{Type}, n_args::Int)::Bool
    arity = spec.arity
    if spec.exact_arity ? (arity != n_args) : (arity > n_args)
        return false
    end
    if spec.is_simple
        arity == 0 && return true
        _type_matches(types[1], spec.arg1) || return false
        arity == 1 && return true
        _type_matches(types[2], spec.arg2) || return false
        arity == 2 && return true
        _type_matches(types[3], spec.arg3) || return false
        arity == 3 && return true
        @inbounds for i in 4:arity
            _type_matches(types[i], spec.extra_args[i - 3]) || return false
        end
        return true
    end
    return Tuple{fn_type, ntuple(i -> types[i], n_args)...} <: spec.sig
end

"""Look up the matched arity (or `-1` miss / `-2` fallback) for 1 argument type."""
@inline function _lookup_arity(entry::FunctionMethodsEntry, @nospecialize(t1::Type))::Int
    if entry.single_simple
        spec = @inbounds entry.specs[1]
        arity = spec.arity
        arity == 0 && return 0
        arity == 1 && return _type_matches(t1, spec.arg1) ? 1 : -1
        return -1
    end
    entry.use_fallback && return -2
    fn_type = entry.fn_type
    specs = entry.specs
    if !entry.has_incomparable
        for spec in specs
            _spec_matches_1(spec, fn_type, t1) && return spec.arity
        end
        return -1
    end
    first_spec = nothing
    for spec in specs
        if _spec_matches_1(spec, fn_type, t1)
            if first_spec === nothing
                first_spec = spec
            elseif !Base.morespecific(first_spec.sig, spec.sig)
                # Potential method ambiguity: defer to Julia's `which` to preserve exact MethodError.
                return -2
            end
        end
    end
    return first_spec === nothing ? -1 : first_spec.arity
end

"""Look up the matched arity (or `-1` miss / `-2` fallback) for 2 argument types."""
@inline function _lookup_arity(entry::FunctionMethodsEntry, @nospecialize(t1::Type), @nospecialize(t2::Type))::Int
    if entry.single_simple
        spec = @inbounds entry.specs[1]
        arity = spec.arity
        arity == 0 && return 0
        arity == 1 && return _type_matches(t1, spec.arg1) ? 1 : -1
        arity == 2 && return (_type_matches(t1, spec.arg1) && _type_matches(t2, spec.arg2)) ? 2 : -1
        return -1
    end
    entry.use_fallback && return -2
    fn_type = entry.fn_type
    specs = entry.specs
    if !entry.has_incomparable
        for spec in specs
            _spec_matches_2(spec, fn_type, t1, t2) && return spec.arity
        end
        return -1
    end
    first_spec = nothing
    for spec in specs
        if _spec_matches_2(spec, fn_type, t1, t2)
            if first_spec === nothing
                first_spec = spec
            elseif !Base.morespecific(first_spec.sig, spec.sig)
                return -2
            end
        end
    end
    return first_spec === nothing ? -1 : first_spec.arity
end

"""Look up the matched arity (or `-1` miss / `-2` fallback) for 3 argument types."""
@inline function _lookup_arity(entry::FunctionMethodsEntry, @nospecialize(t1::Type), @nospecialize(t2::Type), @nospecialize(t3::Type))::Int
    if entry.single_simple
        spec = @inbounds entry.specs[1]
        arity = spec.arity
        arity == 0 && return 0
        arity == 1 && return _type_matches(t1, spec.arg1) ? 1 : -1
        arity == 2 && return (_type_matches(t1, spec.arg1) && _type_matches(t2, spec.arg2)) ? 2 : -1
        arity == 3 && return (_type_matches(t1, spec.arg1) && _type_matches(t2, spec.arg2) && _type_matches(t3, spec.arg3)) ? 3 : -1
        return -1
    end
    entry.use_fallback && return -2
    fn_type = entry.fn_type
    specs = entry.specs
    if !entry.has_incomparable
        for spec in specs
            _spec_matches_3(spec, fn_type, t1, t2, t3) && return spec.arity
        end
        return -1
    end
    first_spec = nothing
    for spec in specs
        if _spec_matches_3(spec, fn_type, t1, t2, t3)
            if first_spec === nothing
                first_spec = spec
            elseif !Base.morespecific(first_spec.sig, spec.sig)
                return -2
            end
        end
    end
    return first_spec === nothing ? -1 : first_spec.arity
end

"""Look up the matched arity (or `-1` miss / `-2` fallback) for a vector of argument types."""
@inline function _lookup_arity(entry::FunctionMethodsEntry, types::AbstractVector{Type})::Int
    n_args = length(types)
    n_args == 1 && return _lookup_arity(entry, @inbounds types[1])
    n_args == 2 && return _lookup_arity(entry, @inbounds(types[1]), @inbounds(types[2]))
    n_args == 3 && return _lookup_arity(entry, @inbounds(types[1]), @inbounds(types[2]), @inbounds(types[3]))
    entry.use_fallback && return -2
    fn_type = entry.fn_type
    specs = entry.specs
    if !entry.has_incomparable
        for spec in specs
            _spec_matches_vec(spec, fn_type, types, n_args) && return spec.arity
        end
        return -1
    end
    first_spec = nothing
    for spec in specs
        if _spec_matches_vec(spec, fn_type, types, n_args)
            if first_spec === nothing
                first_spec = spec
            elseif !Base.morespecific(first_spec.sig, spec.sig)
                return -2
            end
        end
    end
    return first_spec === nothing ? -1 : first_spec.arity
end

# ---------------------------------------------------------------------------
# Return-type lookup & precomputation
# ---------------------------------------------------------------------------

"""Check whether a cached return-type entry matches `n_refs` step references."""
@inline function _rt_entry_matches_refs(cached::ReturnTypeCacheEntry, refs::AbstractVector, n_refs::Int)::Bool
    cached.nargs == n_refs || return false
    n_refs == 0 && return true
    @inbounds refs[1].type === cached.t1 || return false
    n_refs == 1 && return true
    @inbounds refs[2].type === cached.t2 || return false
    n_refs == 2 && return true
    @inbounds refs[3].type === cached.t3 || return false
    n_refs == 3 && return true
    @inbounds for i in 4:n_refs
        refs[i].type === cached.extra[i - 3] || return false
    end
    return true
end

"""Check whether a cached return-type entry matches a concrete type tuple `arg_types`."""
@inline function _rt_entry_matches_tuple(cached::ReturnTypeCacheEntry, arg_types::Tuple)::Bool
    n_args = length(arg_types)
    cached.nargs == n_args || return false
    n_args == 0 && return true
    arg_types[1] === cached.t1 || return false
    n_args == 1 && return true
    arg_types[2] === cached.t2 || return false
    n_args == 2 && return true
    arg_types[3] === cached.t3 || return false
    n_args == 3 && return true
    @inbounds for i in 4:n_args
        arg_types[i] === cached.extra[i - 3] || return false
    end
    return true
end

"""Construct a `ReturnTypeCacheEntry` storing the first three types inline."""
function _make_rt_cache_entry(arg_types::Tuple, return_type)::ReturnTypeCacheEntry
    n_args = length(arg_types)
    t1 = n_args >= 1 ? arg_types[1] : nothing
    t2 = n_args >= 2 ? arg_types[2] : nothing
    t3 = n_args >= 3 ? arg_types[3] : nothing
    extra = n_args > 3 ? Any[arg_types[i] for i in 4:n_args] : Any[]
    return ReturnTypeCacheEntry(n_args, t1, t2, t3, extra, return_type)
end

"""Infer and atomically cache the return type of `entry` for concrete type tuple `arg_types`."""
function _cache_return_type!(entry::FunctionMethodsEntry, arg_types::Tuple)
    for cached in entry.return_types
        _rt_entry_matches_tuple(cached, arg_types) && return cached.return_type
    end
    return_type = _callable_return_type(entry.fn, entry.caster, arg_types)
    lock(entry.lock) do
        old_entries = entry.return_types
        for cached in old_entries
            _rt_entry_matches_tuple(cached, arg_types) && return cached.return_type
        end
        # Copy-on-write vector replacement keeps concurrent lock-free readers safe.
        updated = Vector{ReturnTypeCacheEntry}(undef, length(old_entries) + 1)
        copyto!(updated, 1, old_entries, 1, length(old_entries))
        updated[end] = _make_rt_cache_entry(arg_types, return_type)
        entry.return_types = updated
        return return_type
    end
end

"""Look up or lazily infer the 0-arg return type of `entry` (lock-free on hit)."""
@inline function _lookup_return_type(entry::FunctionMethodsEntry)
    for cached in entry.return_types
        cached.nargs == 0 && return cached.return_type
    end
    return _cache_return_type!(entry, ())
end

"""Look up or lazily infer the 1-arg return type of `entry` (lock-free on hit)."""
@inline function _lookup_return_type(entry::FunctionMethodsEntry, @nospecialize(t1::Type))
    for cached in entry.return_types
        cached.nargs == 1 && cached.t1 === t1 && return cached.return_type
    end
    return _cache_return_type!(entry, (t1,))
end

"""Look up or lazily infer the 2-arg return type of `entry` (lock-free on hit)."""
@inline function _lookup_return_type(entry::FunctionMethodsEntry, @nospecialize(t1::Type), @nospecialize(t2::Type))
    for cached in entry.return_types
        cached.nargs == 2 && cached.t1 === t1 && cached.t2 === t2 && return cached.return_type
    end
    return _cache_return_type!(entry, (t1, t2))
end

"""Look up or lazily infer the 3-arg return type of `entry` (lock-free on hit)."""
@inline function _lookup_return_type(entry::FunctionMethodsEntry, @nospecialize(t1::Type), @nospecialize(t2::Type), @nospecialize(t3::Type))
    for cached in entry.return_types
        cached.nargs == 3 && cached.t1 === t1 && cached.t2 === t2 && cached.t3 === t3 && return cached.return_type
    end
    return _cache_return_type!(entry, (t1, t2, t3))
end

"""Look up or lazily infer the return type of `entry` for step `refs` (lock-free on hit)."""
function _lookup_return_type(entry::FunctionMethodsEntry, refs::AbstractVector)
    n_refs = length(refs)
    for cached in entry.return_types
        _rt_entry_matches_refs(cached, refs, n_refs) && return cached.return_type
    end
    arg_types = ntuple(i -> @inbounds(refs[i].type), n_refs)
    return _cache_return_type!(entry, arg_types)
end

"""Overflow-safe check that `base^exp <= limit` for non-negative integers."""
@inline function _pow_within_limit(base::Int, exp::Int, limit::Int)::Bool
    total = 1
    for _ in 1:exp
        total *= base
        total > limit && return false
    end
    return true
end

"""Precompute cached return types for one simple `MethodSpec` over matching `concrete_types`."""
function _precompute_simple_spec_return_types!(
        entry::FunctionMethodsEntry,
        spec::MethodSpec,
        concrete_types::Vector{Type},
    )
    arity = spec.arity
    candidates = Vector{Vector{Type}}(undef, arity)
    for slot_idx in 1:arity
        expected = _spec_arg(spec, slot_idx)
        matched = Type[T for T in concrete_types if _type_matches(T, expected)]
        isempty(matched) && return nothing
        candidates[slot_idx] = matched
    end
    # Guard against combinatorial explosion on high-arity methods with many matching types.
    total = 1
    for slot_candidates in candidates
        total *= length(slot_candidates)
        total > 4096 && return nothing
    end
    for combo in Iterators.product(candidates...)
        _cache_return_type!(entry, combo)
    end
    return nothing
end

"""Eagerly populate `entry.return_types` for concrete architecture types matching `entry.specs`."""
function _precompute_entry_return_types!(entry::FunctionMethodsEntry, concrete_types::Vector{Type})
    entry.use_fallback && return nothing
    entry.wrapper.cache !== nothing && return nothing
    for spec in entry.specs
        arity = spec.arity
        if arity == 0
            _cache_return_type!(entry, ())
        elseif spec.is_simple
            _precompute_simple_spec_return_types!(entry, spec, concrete_types)
        elseif _pow_within_limit(length(concrete_types), arity, 512)
            # Non-simple method (e.g. coupled `where`): only precompute small domains.
            for combo in Iterators.product(ntuple(_ -> concrete_types, arity)...)
                if Tuple{entry.fn_type, combo...} <: spec.sig
                    _cache_return_type!(entry, combo)
                end
            end
        end
    end
    return nothing
end
