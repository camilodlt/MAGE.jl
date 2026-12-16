####################
# LIBRARY
####################

"""
Parent of all concrete Libraries
"""
abstract type AbstractLibrary end

"""
A Library Holds ALL functions that return a 'type' for MAGE

Callable functions come in bundles of FunctionWrappers.

So the Library first store the bundles and then unpacks them to create
the internal library.
"""
struct Library <: AbstractLibrary
    bundles::Vector{FunctionBundle}
    library::Vector{FunctionWrapper}
    cache_config::AbstractCacheConfig

    @doc """
        Library(bundles::Vector{FunctionBundle})

    Creates a library adding all function bundles. 

    The vector of FunctionBundles is `deepcopy`ed so that changes to that vector 
    don't affect the Library. 

    The internal library of FunctionWrappers is empty.
    """
    function Library(
            bundles::Vector{FunctionBundle};
            cache_config::AbstractCacheConfig = NoCacheConfig()
        )
        if cache_config isa CacheConfig
            @info "Cache Config is not empty. A cache will be added to each function wrapper at unpacking unless the wrapper already has one"
        end
        return new(deepcopy(bundles), [], cache_config)
    end
end

"""
    size(library::AbstractLibrary)

Returns the size of the internal library (that holds FunctionWrappers).
"""
Base.size(library::AbstractLibrary) = length(library.library)

"""
    length(library::AbstractLibrary)

Returns the size of the internal library (that holds FunctionWrappers).
"""
Base.length(library::AbstractLibrary) = length(library.library)


"""
Indexes the internal library at a given index.
"""
Base.getindex(library::AbstractLibrary, i::Int)::FunctionWrapper = library.library[i]


"""
Iterates the internal library.
"""
Base.iterate(library::AbstractLibrary, state = 1) =
    state > length(library.library) ? nothing : (library.library[state], state + 1)


"""
Logs Cache state for all functions in the library
"""
function _log_cache_state(library::AbstractLibrary)
    for fnw in library.library
        if !isnothing(fnw.cache)
            @info "Fn $(fnw.name) cache info : $(cache_info(fnw.cache))"
        end
    end
    return
end

"""
    add_bundle_to_library!(library::AbstractLibrary, bundle::FunctionBundle)::Int

Adds a bundle to the bundles of the Library.

Returns the length of the internal bundles after addition (nb of bundles in the Library).
"""
function add_bundle_to_library!(library::AbstractLibrary, bundle::FunctionBundle)::Int
    bump_library_decode_version!()
    push!(library.bundles, bundle)
    return length(library.bundles)
end

"""
Index the library with the name of a function
"""
function Base.getindex(library::AbstractLibrary, name::Symbol)
    for fn in library
        if fn.name == name
            return fn
        end
    end
    return
end

function get_index_from_symbol(library::AbstractLibrary, name::Symbol)
    idx = 1
    for fn in library
        if fn.name == name
            return idx
        end
        idx += 1
    end
    throw("Fn $name not found")
    return
end

"""
From all the bundles in the Library, it *unpacks* them and adds ALL
functions to the internal list of functions.

It's a way of having all functions (comming from multiple bundles)
in the same place. 

This operation is meant to be run once, after all bundles have been added to the Library.

**Caveats**: 

- This functions will replace the previous (if any) content of the internal list of fns
 of the Library. A warning is given if the list of functions was not empty.
- A warning is also given if the bundles, after unpacking, resulted in an empty list of functions.


Returns the number of functions in Library (after unpacking).
"""
function unpack_bundles_in_library!(library::AbstractLibrary)::Int
    bump_library_decode_version!()
    @info "Unpacking Functions"
    if length(library.library) > 0
        @warn "Library had functions in the library. Those will be replaced after bundle unpack"
    end
    new_lib = []
    for bundle in library.bundles
        for fn in bundle
            push!(new_lib, fn)
        end
    end
    n_fn = length(new_lib)
    if n_fn == 0
        @warn "The unpack of the bundles resulted in an empty list of functions"
    else
        empty!(library.library)
        push!(library.library, new_lib...) # Keep the same obj vector
    end
    # add cache to every fn id needed
    _add_cache_to_all_library!(library, library.cache_config)
    return n_fn
end

function _add_cache_to_all_library!(library::AbstractLibrary, cache_config::CacheConfig)
    for fnw in library.library
        if isnothing(fnw.cache)
            fnw.cache = _create_fn_cache(cache_config) # bc fnw is mutable
            @info "Cache added to $(fnw.name): $(fnw.cache)"
        else
            @info "Cache not added to $(fnw.name) because it already had one"
        end
    end
    return
end

function _add_cache_to_all_library!(library::AbstractLibrary, cache_config::NoCacheConfig)
    @info "Library with no cache."
    return
end

"""
    list_functions_names(library::Library;symbol::Bool = false)

Returns the names of all the functions in the library.

Useful for reproducibility.

The vector can be asked as a vector of strings or a vector of symbols. 
"""
function list_functions_names(
        library::Library;
        symbol::Bool = false,
    )::Union{Vector{Symbol}, Vector{String}}
    names = []
    for fn in library.library
        name_ = fn.name
        if !symbol
            name_ = String(name_)
        end
        push!(names, name_)
    end
    return identity.(names)
end

function _fn_table_escape_cell(text::AbstractString)::String
    clean = replace(String(text), "\r\n" => "\n")
    clean = replace(clean, '\r' => '\n')
    clean = strip(clean)
    clean = replace(clean, "|" => "\\|")
    clean = replace(clean, "\n" => "<br>")
    return clean
end

function _fn_table_markdown(library::AbstractLibrary)::String
    lines = String[
        "| Fn | Description |",
        "| --- | --- |",
    ]
    for fn in library
        name_cell = _fn_table_escape_cell(String(fn.name))
        desc_cell = _fn_table_escape_cell(fn.description)
        push!(lines, "| $(name_cell) | $(desc_cell) |")
    end
    return join(lines, "\n")
end

"""
    print_function_table(library::AbstractLibrary)

Prints a markdown table with two columns:
- `Fn`
- `Description`
"""
function print_function_table(library::AbstractLibrary)
    table_md = _fn_table_markdown(library)
    println(table_md)
    return nothing
end

"""
    write_function_table(library::AbstractLibrary, path::AbstractString)

Writes a markdown table (`Fn | Description`) to `path`.
"""
function write_function_table(library::AbstractLibrary, path::AbstractString)
    table_md = _fn_table_markdown(library)
    open(path, "w") do io
        write(io, table_md * "\n")
    end
    return path
end

####################
# METALIBRARY
####################

"""
Parent of all concrete MetaLibraries
"""
abstract type AbstractMetaLibrary end


"""
A MetaLibrary holds multiple Libraries. A Library holds functions.
"""
struct MetaLibrary <: AbstractMetaLibrary
    libraries::Vector{<:AbstractLibrary}
    methods_table::MetaLibraryMethodsTable

    @doc """
        MetaLibrary(libs::Vector{<:AbstractLibrary})

    From a vector of libraries, they will be unpacked and added to the MetaLibrary.


    **Caveats**: 

    - The vector of libraries can't be empty.
    - The libraries will be unpacked one by one
    - The libraries can't be empty

    """
    function MetaLibrary(libs::Vector{<:AbstractLibrary})
        @assert length(libs) > 0 "Lib has to have at least one bundle"
        for lib in libs
            n_fns = unpack_bundles_in_library!(lib)
            @assert n_fns > 0 "Lib can't be empty"
        end
        for lib in libs
            for fn in lib
                # @show fn.name
                _verify_last_arg_is_vararg!(fn.fn)
            end
        end
        return new(libs, _build_meta_methods_table(libs))
    end
end

"""Return `ml.methods_table`, syncing incrementally only when `library_decode_version()` has advanced."""
@inline function _ensure_methods_table_synced!(ml::MetaLibrary)::MetaLibraryMethodsTable
    methods_table = ml.methods_table
    if methods_table.version != library_decode_version()
        _sync_meta_methods_table!(methods_table, ml.libraries)
    end
    return methods_table
end

"""
    build_methods_table!(ml::MetaLibrary, ma::modelArchitecture)

Sync `ml.methods_table` with any library edits and eagerly precompute inferred
return types for all matching concrete input and chromosome type combinations
declared in `ma`.
"""
function build_methods_table!(ml::MetaLibrary, ma::modelArchitecture)::MetaLibraryMethodsTable
    methods_table = _ensure_methods_table_synced!(ml)
    concrete_types = Type[]
    for T in ma.inputs_types
        isconcretetype(T) && !any(U -> U === T, concrete_types) && push!(concrete_types, T)
    end
    for T in ma.chromosomes_types
        isconcretetype(T) && !any(U -> U === T, concrete_types) && push!(concrete_types, T)
    end
    for lib_table in methods_table.libraries
        for entry in lib_table.entries
            _precompute_entry_return_types!(entry, concrete_types)
        end
    end
    return methods_table
end

"""
    list_functions_names(meta_library::MetaLibrary)

Returns a vector of vectors (one per library). Each vector is a list of functions inside
the library.
"""
function list_functions_names(meta_library::MetaLibrary)::Vector{Vector{String}}
    names_ = []
    for lib in meta_library.libraries
        push!(names_, list_functions_names(lib))
    end
    return names_
end

"""
    print_function_table(meta_library::AbstractMetaLibrary)

Prints one markdown function table per library in the MetaLibrary.
"""
function print_function_table(meta_library::AbstractMetaLibrary)
    for (idx, lib) in enumerate(meta_library.libraries)
        println("## Library $(idx)")
        print_function_table(lib)
        idx < length(meta_library.libraries) && println()
    end
    return nothing
end

"""
    write_function_table(meta_library::AbstractMetaLibrary, path::AbstractString)

Writes one markdown function table per library in the MetaLibrary to `path`.
"""
function write_function_table(meta_library::AbstractMetaLibrary, path::AbstractString)
    lines = String[]
    for (idx, lib) in enumerate(meta_library.libraries)
        push!(lines, "## Library $(idx)")
        push!(lines, _fn_table_markdown(lib))
        idx < length(meta_library.libraries) && push!(lines, "")
    end
    open(path, "w") do io
        write(io, join(lines, "\n") * "\n")
    end
    return path
end


"""
    size(ml::AbstractMetaLibrary)

Returns the number of libraries in the MetaLibrary.
"""
Base.size(ml::AbstractMetaLibrary) = length(ml.libraries)

"""
    length(ml::AbstractMetaLibrary)

Returns the number of libraries in the MetaLibrary.
"""
Base.length(ml::AbstractMetaLibrary) = size(ml)


"""
Returns the library at a given index.
"""
Base.getindex(ml::AbstractMetaLibrary, i::Int) = ml.libraries[i]


"""

Iterates over all libraries in the MetaLibrary
"""
Base.iterate(ml::AbstractMetaLibrary, state = 1) =
    state > length(ml.libraries) ? nothing : (ml.libraries[state], state + 1)


"""
Logs Cache state for all functions in each lib
"""
function _log_cache_state(ml::AbstractMetaLibrary)
    return _log_cache_state.(ml.libraries)
end
