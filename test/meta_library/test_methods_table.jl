using Test, MAGE

@testset "MethodsTable & build_methods_table!" begin
    @testset "Case 1: multi-method most-specific ordering" begin
        f_multi(x::Number, args...) = x
        f_multi(x::Number, y::Float64, args...) = x + y
        f_multi(x::Number, y::Float64, z::Float64, args...) = x + y + z

        b = FunctionBundle(float_caster, () -> 0.0)
        MAGE.append_method!(b, f_multi, :f_multi)
        ml = MetaLibrary([Library([b])])
        entry = ml.methods_table.libraries[1].entries[1]

        @test !entry.has_incomparable
        @test [Int(s.arity) for s in entry.specs] == [3, 2, 1]
        @test MAGE._lookup_arity(entry, Float64, Float64, Float64) == 3
        @test MAGE._lookup_arity(entry, Int, Float64, Float64) == 3
        @test MAGE._lookup_arity(entry, Float64, Float64, Int) == 2
        @test MAGE._lookup_arity(entry, Float64, Int, Float64) == 1
        @test MAGE._lookup_arity(entry, String, Float64, Float64) == -1
    end

    @testset "Case 2: disjoint vs. ambiguous vs. tie-breaker" begin
        f_disjoint(x::String, args...) = length(x)
        f_disjoint(x::Vector, args...) = length(x)

        f_ambig(x::Float64, args...) = 1
        f_ambig(x::Number, y::Number, args...) = 2

        f_tied(x::Float64, args...) = 1
        f_tied(x::Number, y::Number, args...) = 2
        f_tied(x::Float64, y::Float64, args...) = 3

        b = FunctionBundle(integer_caster, () -> 0)
        MAGE.append_method!(b, f_disjoint, :f_disjoint)
        MAGE.append_method!(b, f_ambig, :f_ambig)
        MAGE.append_method!(b, f_tied, :f_tied)
        ml = MetaLibrary([Library([b])])

        e_disj = ml.methods_table.libraries[1].entries[1]
        @test !e_disj.has_incomparable
        @test MAGE._lookup_arity(e_disj, String, Int, Int) == 1
        @test MAGE._lookup_arity(e_disj, Vector{Int}, Int, Int) == 1
        @test MAGE._lookup_arity(e_disj, Int, Int, Int) == -1

        e_ambig = ml.methods_table.libraries[1].entries[2]
        @test e_ambig.has_incomparable
        @test MAGE._lookup_arity(e_ambig, Int, Float64, Float64) == 2
        @test MAGE._lookup_arity(e_ambig, Float64, String, String) == 1
        # Ambiguous call defers to Julia's `which` (-2) so exact MethodError is preserved
        @test MAGE._lookup_arity(e_ambig, Float64, Float64, Float64) == -2
        @test_throws ErrorException which(f_ambig, Tuple{Float64, Float64, Float64})

        e_tied = ml.methods_table.libraries[1].entries[3]
        @test e_tied.has_incomparable
        @test MAGE._lookup_arity(e_tied, Float64, Float64, Float64) == 2  # tie-breaker M3 wins
        @test MAGE._lookup_arity(e_tied, Float64, Int, Float64) == -2     # still ambiguous between M1 & M2
    end

    @testset "Case 3: coupled vs. uncoupled where parameters" begin
        f_uncoupled(x::T, args...) where {T<:Number} = x
        f_coupled(x::T, y::T, args...) where {T<:Number} = x + y

        b = FunctionBundle(float_caster, () -> 0.0)
        MAGE.append_method!(b, f_uncoupled, :f_uncoupled)
        MAGE.append_method!(b, f_coupled, :f_coupled)
        ml = MetaLibrary([Library([b])])

        e_u = ml.methods_table.libraries[1].entries[1]
        @test e_u.single_simple
        @test e_u.specs[1].is_simple
        @test MAGE._lookup_arity(e_u, Float64, String, String) == 1
        @test MAGE._lookup_arity(e_u, Int, String, String) == 1
        @test MAGE._lookup_arity(e_u, String, Float64, Float64) == -1

        e_c = ml.methods_table.libraries[1].entries[2]
        @test !e_c.specs[1].is_simple
        @test MAGE._lookup_arity(e_c, Float64, Float64, String) == 2
        @test MAGE._lookup_arity(e_c, Int, Int, String) == 2
        @test MAGE._lookup_arity(e_c, Float64, Int, Float64) == -1
        @test MAGE._lookup_arity(e_c, Int, Float64, Float64) == -1
    end

    @testset "build_methods_table!(ml, ma) precomputes return types" begin
        arch = modelArchitecture([Float64, Float64], [1, 1], [Float64], [Float64], [1])
        ml = MetaLibrary([Library(MAGE.get_scalar_sr_bundles(); cache_config=NoCacheConfig())])
        build_methods_table!(ml, arch)
        for entry in ml.methods_table.libraries[1].entries
            @test !isempty(entry.return_types)
            @test entry.fallback_return_type === Float64
            for r in entry.return_types
                @test r.return_type === Float64
            end
        end
    end

    @testset "Incremental sync on library extend, shrink, and in-place edit" begin
        arch = modelArchitecture([Float64, Float64], [1, 1], [Float64], [Float64], [1])
        ml = MetaLibrary([Library(MAGE.get_scalar_sr_bundles(); cache_config=NoCacheConfig())])
        build_methods_table!(ml, arch)
        orig_n = length(ml[1])
        first_entry = ml.methods_table.libraries[1].entries[1]

        # Extend library with a new bundle
        b_extra = FunctionBundle(float_caster, () -> 0.0)
        MAGE.append_method!(b_extra, (x::Float64, args...) -> 2.0 * x, :double_x)
        push!(ml[1].library, b_extra.functions[1])
        MAGE.bump_library_decode_version!()
        MAGE._ensure_methods_table_synced!(ml)
        @test length(ml.methods_table.libraries[1].entries) == orig_n + 1
        @test ml.methods_table.libraries[1].entries[1] === first_entry  # untouched entry preserved!
        @test MAGE._lookup_arity(ml.methods_table.libraries[1].entries[end], Float64, Float64, Float64) == 1

        # Shrink library back
        pop!(ml[1].library)
        MAGE.bump_library_decode_version!()
        MAGE._ensure_methods_table_synced!(ml)
        @test length(ml.methods_table.libraries[1].entries) == orig_n
        @test ml.methods_table.libraries[1].entries[1] === first_entry

        # In-place fallback edit invalidates only changed entries
        ml[1][1].fallback = () -> Int(0)
        MAGE.bump_library_decode_version!()
        MAGE._ensure_methods_table_synced!(ml)
        @test ml.methods_table.libraries[1].entries[1] !== first_entry
        @test ml.methods_table.libraries[1].entries[1].fallback_return_type === Int
    end

    @testset "Oracle parity with hasmethod/which across standard libraries" begin
        probe_types = Type[Float64, Int, String, Vector{Int}]
        for bundles in (
            MAGE.get_scalar_sr_bundles(),
            MAGE.get_float_bundles(),
            MAGE.get_integer_bundles(),
            MAGE.get_listinteger_bundles(),
        )
            ml = MetaLibrary([Library(bundles; cache_config=NoCacheConfig())])
            entries = ml.methods_table.libraries[1].entries
            for (idx, fw) in enumerate(ml[1].library)
                entry = entries[idx]
                for t1 in probe_types, t2 in probe_types, t3 in probe_types
                    sig = Tuple{t1, t2, t3}
                    got = MAGE._lookup_arity(entry, t1, t2, t3)
                    if hasmethod(fw.fn, sig)
                        expected = try
                            which(fw.fn, sig).nargs - 2
                        catch
                            -2
                        end
                        @test got == expected || got == -2
                    else
                        @test got == -1
                    end
                end
            end
        end
    end

    @testset "Regression: non-vararg methods, SourceBackedFunction, unhooked edits, overflow, re-entrancy" begin
        # Non-vararg Julia method defers safely to Julia `which` instead of returning -1.
        f_non_vararg(x::Float64, y::Float64) = x + y
        fw_nv = FunctionWrapper(f_non_vararg, :f_non_vararg, nothing, () -> 0.0)
        entry_nv = MAGE._build_function_methods_entry(fw_nv)
        @test entry_nv.use_fallback
        @test MAGE._lookup_arity(entry_nv, Float64, Float64) == -2

        # SourceBackedFunction with non-simple coupled `where` method uses runtime_fn's type.
        f_sbf_coupled(x::T, y::T, args...) where {T<:Number} = x + y
        f_sbf_unary(x::Float64, args...) = 2.0 * x
        sbf = MAGE.SourceBackedFunction(
            :sbf_coupled, "source", Symbol[:x, :y], DataType[Float64, Float64], Float64,
            f_sbf_coupled, Dict{Symbol,Any}(), NamedTuple(), :TestMod,
        )
        b_sbf = FunctionBundle(float_caster, () -> 0.0)
        MAGE.append_method!(b_sbf, sbf, :sbf_coupled)
        ml_sbf = MetaLibrary([Library([b_sbf])])
        e_sbf = ml_sbf.methods_table.libraries[1].entries[1]
        @test !e_sbf.use_fallback
        @test !e_sbf.specs[1].is_simple
        @test MAGE._lookup_arity(e_sbf, Float64, Float64, Int) == 2
        @test MAGE._lookup_arity(e_sbf, Float64, Int, Int) == -1

        # Unhooked in-place mutation of SourceBackedFunction.runtime_fn without version bump
        # is still caught by `_methods_entry` via `has_mutable_sig`.
        # (Library deep-copies bundles, so mutate the live wrapper's SourceBackedFunction.)
        ml_sbf[1][1].fn.runtime_fn = f_sbf_unary
        refreshed = MAGE._methods_entry(ml_sbf.methods_table, ml_sbf.libraries, 1, 1, ml_sbf[1][1])
        @test refreshed !== e_sbf
        @test MAGE._lookup_arity(refreshed, Float64, Int, Int) == 1

        # Overflow-safe exponentiation guard does not wrap around on large exponents.
        @test !MAGE._pow_within_limit(2, 65, 512)
        @test MAGE._pow_within_limit(2, 9, 512)
        @test !MAGE._pow_within_limit(2, 10, 512)

        # Re-entrant `_NodeOpCache` acquisition isolates inner cache from outer cache.
        outer = MAGE._acquire_decode_op_cache()
        @test outer.in_use
        inner = MAGE._acquire_decode_op_cache()
        @test inner !== outer
        MAGE._release_decode_op_cache!(inner)
        @test outer.in_use
        MAGE._release_decode_op_cache!(outer)
        @test !outer.in_use

        # PreparedPopulation exposes :sequences in propertynames and matches active_step_count.
        arch = modelArchitecture([Float64, Float64], [1, 1], [Float64], [Float64], [1])
        ml_sr = MetaLibrary([Library(MAGE.get_scalar_sr_bundles(); cache_config=NoCacheConfig())])
        build_methods_table!(ml_sr, arch)
        shared, g = make_evolvable_utgenome(arch, ml_sr, nodeConfig(5, 1, 3, 2))
        initialize_genome!(g)
        correct_all_nodes!(g, arch, ml_sr, shared)
        pop_progs = MAGE.PopulationPrograms([MAGE.decode_with_output_nodes(g, ml_sr, arch, shared)])
        for merge in (true, false)
            prep = prepare_population(CompiledEvaluator(), pop_progs, arch, ml_sr; merge=merge)
            @test :sequences in propertynames(prep)
            @test getfield(prep, :_sequences)[] === nothing
            cnt = MAGE.active_step_count(prep)
            @test getfield(prep, :_sequences)[] === nothing
            @test cnt == sum(length(s.steps) for s in prep.sequences)
            @test getfield(prep, :_sequences)[] !== nothing
        end

        # Unhooked library growth (multiple new wrappers without version bump) indexes all new
        # entries in `by_wrapper` when `_resync_entry!` runs.
        b_grow = FunctionBundle(float_caster, () -> 0.0)
        MAGE.append_method!(b_grow, (x::Float64, args...) -> x + 1.0, :grow_a)
        MAGE.append_method!(b_grow, (x::Float64, args...) -> x + 2.0, :grow_b)
        ml_grow = MetaLibrary([Library(MAGE.get_scalar_sr_bundles(); cache_config=NoCacheConfig())])
        n0 = length(ml_grow[1])
        push!(ml_grow[1].library, b_grow.functions[1])
        push!(ml_grow[1].library, b_grow.functions[2])
        # Deliberately omit bump_library_decode_version!() and query only the first new slot.
        MAGE._methods_entry(ml_grow.methods_table, ml_grow.libraries, 1, n0 + 1, ml_grow[1][n0 + 1])
        @test haskey(ml_grow.methods_table.by_wrapper, ml_grow[1][n0 + 1])
        @test haskey(ml_grow.methods_table.by_wrapper, ml_grow[1][n0 + 2])

        # Explicitly linking two Programs to a SharedInput via `replace_shared_inputs!(p, shared)`
        # preserves shared in-place mutation semantics while freshly decoded programs remain CoW.
        p_link1 = MAGE.decode_with_output_nodes(g, ml_sr, arch, shared)
        p_link2 = MAGE.decode_with_output_nodes(g, ml_sr, arch, shared)
        shared_link = similar(shared)
        replace_shared_inputs!(p_link1, shared_link)
        replace_shared_inputs!(p_link2, shared_link)
        replace_shared_inputs!(p_link1, [7.0, 9.0])
        @test MAGE.get_node_value(shared_link[1]) == 7.0
        @test MAGE.get_node_value(p_link2[1].program_inputs[1]) == 7.0

        # goldman_mutation! handles non-Vector{CGPElement} NodeMaterial cleanly.
        g_abs = deepcopy(g)
        n_abs = g_abs.genomes[1].chromosome[1]
        n_abs.node_material = MAGE.NodeMaterial(MAGE.AbstractElement[n_abs.node_material.material...])
        @test !(n_abs.node_material.material isa Vector{CGPElement})
        res_abs = MAGE.goldman_mutation!(g_abs, 1, arch, ml_sr, shared)
        @test res_abs.active >= 0
    end
end
