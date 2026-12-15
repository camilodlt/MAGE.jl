using Logging, MAGE, Random, Test
include("../programs/fixtures/decode_helpers.jl")

"""Build a scalar SR parent with its output fixed to the last node."""
function goldman_sr(n)
    arch = modelArchitecture(fill(Float64, 10), ones(Int, 10), [Float64], [Float64], [1])
    ml = MetaLibrary([Library(MAGE.get_scalar_sr_bundles())])
    shared, genome = make_evolvable_utgenome(arch, ml, nodeConfig(n, 1, 3, 10))
    initialize_genome!(genome)
    output = only(genome.output_nodes)
    output[2].value = n + 10  # account for the ten shared inputs
    MAGE.set_node_freeze_state(output[2])
    return (; genome, arch, ml, shared)
end

"""Compare compiled calls by coordinates and input references across genome copies."""
function goldman_program(programs, arch, ml)
    seq = MAGE.compile_program(programs, arch, ml)
    return [(step.node_key, step.display_name, step.inputs) for step in seq.steps]
end

"""Snapshot all genes, including unused connections and outputs."""
function goldman_snapshot(genome)
    return [MAGE.node_to_vector.(row.chromosome) for row in genome.genomes],
        MAGE.node_to_vector.(genome.output_nodes)
end

"""Use a fresh decode as an independent oracle for cached positions."""
function goldman_entry(genome, arch, ml, shared)
    programs = MAGE.decode_with_output_nodes(genome, ml, arch, shared)
    entry = capture_active_nodes!(ActiveNodeCacheEntry(), genome, programs)
    @test entry.positions == [(n.y_position, n.x_real_position) for n in get_active_nodes(programs)]
    return entry
end

"""Check even the dormant calls, which a successful decode alone would miss."""
function goldman_valid(genome, arch, ml, shared)
    return all(MAGE.check_functionning_node(node, ml[node.y_position], genome, shared, arch)
        for row in genome.genomes for node in row.chromosome)
end

"""Read one Float64 unless the second argument also matches the binary method."""
goldman_dispatch(x::Float64, rest...) = x
"""Read both Float64 inputs when both methods apply."""
goldman_dispatch(x::Float64, y::Float64, rest...) = x + y

@testset "1. Single active mutation changes material and compiled program" begin
    Random.seed!(190)
    with_logger(NullLogger()) do  # initialization logs frozen output genes
        observed = expected = variance = 0.0
        for _ in 1:5000
            (; genome, arch, ml, shared) = goldman_sr(100)
            parent = MAGE.decode_with_output_nodes(genome, ml, arch, shared)
            entry = capture_active_nodes!(ActiveNodeCacheEntry(), genome, parent)
            child = MAGE.pool_copy_genome(genome)
            stats = goldman_mutation!(child, 1, arch, ml, shared; active_positions=entry)
            @test stats.active == 1 && stats.fallbacks == 0 && !entry.valid
            @test stats.steps >= stats.neutral + 1
            ratio = 100 / length(entry.positions)  # inverse hit probability for this parent
            observed += stats.neutral
            expected += ratio - 1
            variance += ratio * (ratio - 1)  # geometric failures before the first active pick
            changed = 0
            for node in get_active_nodes(parent)
                after = child[1][node.x_real_position]
                changed += get_active_node_material(node, ml[1], genome, shared, arch) !=
                    get_active_node_material(after, ml[1], child, shared, arch)
            end
            @test changed == 1
            decoded = MAGE.decode_with_output_nodes(child, ml, arch, shared)
            @test goldman_program(decoded, arch, ml) != goldman_program(parent, arch, ml)
        end
        @test abs(observed - expected) < 5 * sqrt(variance)  # tolerate sampling noise across parents
    end
end

@testset "2. Parent clamp and repeated hits after shrinkage" begin
    Random.seed!(9)
    (; genome, arch, ml, shared) = cache_fixture(n=3)
    for output in genome.output_nodes
        output[2].value = 5  # both outputs share the same root
    end
    for i in 1:3
        node = genome[1][i]
        node[1].value = 1  # chain of three unary identities
        node[2].value = i == 1 ? 1 : i + 1
        MAGE.set_node_freeze_state(node[2])
        i < 3 && MAGE.set_node_freeze_state(node[1])  # force every hit onto the root
    end
    genome[1][3][1].highest_bound = 2  # toggle between identity and a zero-input constant
    for k in (1, 2, 3, 8)
        child = MAGE.pool_copy_genome(genome)
        entry = goldman_entry(child, arch, ml, shared)
        stats = goldman_mutation!(child, k, arch, ml, shared; mutate_inactive=false, active_positions=entry)
        @test stats.active == min(k, 3) && stats.neutral == 0
        @test child[1][3][1].value == (k == 2 ? 1 : 2)
        @test length(entry.positions) == (k == 2 ? 1 : 3)  # positions immediately before the final hit
    end
    @test_throws ArgumentError goldman_mutation!(genome, 0, arch, ml, shared)
end

@testset "3. Read genes and cascade leftovers" begin
    Random.seed!(3)
    (; genome, arch, ml, shared) = cache_fixture(typed=true, n=3)
    node = genome[2][3]
    node[1].value = 1  # integer identity
    node[2].value = 3
    node[3].value = 2
    material = get_active_node_material(node, ml[2], genome, shared, arch)
    @test MAGE._goldman_genes(node, genome, material) == [node[1], node[2], node[3]]
    before = MAGE.node_to_vector(node)
    leftover = false
    for _ in 1:300
        child = MAGE.pool_copy_genome(genome)
        after = child[2][3]
        steps, fallback, skip = MAGE._goldman_cascade!(after, ml[2], child, arch, MAGE._goldman_scratch())
        @test !fallback && !skip
        if steps == 1
            @test MAGE.node_to_vector(after)[4:5] == before[4:5]  # unary call never draws slot two
        elseif after[1].value == 2 && MAGE.node_to_vector(after)[2:5] != before[2:5]
            leftover = true  # the input-free final call retains earlier connection changes
        end
    end
    @test leftover
end

@testset "4. Most specific matching method" begin
    (; genome, arch, ml, shared) = goldman_sr(1)
    bundle = MAGE.FunctionBundle(() -> 0.0)
    MAGE.append_method!(bundle, goldman_dispatch)
    ml[1].library[1] = bundle[1]
    node = genome[1][1]
    node[1].value = 1
    MAGE.set_node_freeze_state(node[1])
    MAGE.set_node_freeze_state(node[2])  # only the binary method offers a mutable gene
    before = MAGE.node_to_vector(node)
    stats = goldman_mutation!(genome, 1, arch, ml, shared)
    @test stats.active == 1
    @test findall(MAGE.node_to_vector(node) .!= before) == [4]
end

@testset "5. Typed chromosomes and shared outputs" begin
    Random.seed!(27)
    (; genome, arch, ml, shared) = cache_fixture(typed=true, n=12)
    root = genome[2][2]
    root[1].value = 3  # number_sum accepts both source types
    root[3].value = 1  # cross to the first Float64 node
    entry = goldman_entry(genome, arch, ml, shared)
    @test (1, 1) in entry.positions
    for mode in (true, false), k in 1:3, _ in 1:30
        child = MAGE.pool_copy_genome(genome)
        slot = copy_active_nodes!(ActiveNodeCacheEntry(), entry)
        stats = goldman_mutation!(child, k, arch, ml, shared; mutate_inactive=mode, active_positions=slot)
        @test stats.active == k && stats.fallbacks == 0
        @test mode || stats.neutral == 0
        @test goldman_valid(child, arch, ml, shared)
        @test !slot.valid
        goldman_entry(child, arch, ml, shared)
    end
    for mode in (true, false), seed in 1:50
        first = MAGE.pool_copy_genome(genome)
        second = MAGE.pool_copy_genome(genome)
        slot = copy_active_nodes!(ActiveNodeCacheEntry(), entry)
        Random.seed!(seed)
        goldman_mutation!(first, 1, arch, ml, shared; mutate_inactive=mode)
        Random.seed!(seed)  # replay the same first change before requesting another
        goldman_mutation!(second, 2, arch, ml, shared; mutate_inactive=mode, active_positions=slot)
        @test slot.positions == goldman_entry(first, arch, ml, shared).positions
    end
    for gene in (root[1], root[2], root[4], root[5])
        MAGE.set_node_freeze_state(gene)  # force a type change on the first input
    end
    @test MAGE._goldman_cascade!(root, ml[2], genome, arch, MAGE._goldman_scratch()) == (1, false, false)
    @test root[3].value == 2
end

@testset "6. Immutable genes, constants, outputs and pick guard" begin
    Random.seed!(4)
    (; genome, arch, ml, shared) = goldman_sr(3)
    child = MAGE.pool_copy_genome(genome; constants=true)
    child[1].chromosome[1] = MAGE.ConstantNode(7.0, 11, 1, 1)
    fixed = child[1][2]
    fixed[1].value = 1
    MAGE.set_node_freeze_state(fixed[1])
    fixed[2].lowest_bound = fixed[2].highest_bound = fixed[2].value
    root = child[1][3]
    root[1].value = 1
    root[2].value = 12  # the immutable node is active
    MAGE.set_node_freeze_state(root[2])
    before = goldman_snapshot(child)
    skipped = 0
    for _ in 1:50
        copy = MAGE.pool_copy_genome(child)
        stats = goldman_mutation!(copy, 1, arch, ml, shared)
        skipped += stats.skipped
        @test stats.neutral == 0 && stats.active == 1
        @test copy[1][1].value[] == 7.0
        @test MAGE.node_to_vector(copy[1][2]) == before[1][1][2]
        @test copy[1][3][2].value == 12
        @test MAGE.node_to_vector.(copy.output_nodes) == before[2]
    end
    @test skipped > 0
    MAGE.set_node_freeze_state(root[1])
    @test_throws ErrorException goldman_mutation!(child, 1, arch, ml, shared; mutate_inactive=false)
    @test goldman_snapshot(child) == before
end

@testset "7. Active-only mutation preserves dormant nodes" begin
    Random.seed!(78)
    (; genome, arch, ml, shared) = goldman_sr(100)
    entry = goldman_entry(genome, arch, ml, shared)
    for _ in 1:100
        child = MAGE.pool_copy_genome(genome)
        stats = goldman_mutation!(child, 1, arch, ml, shared; mutate_inactive=false)
        @test stats.active == 1 && stats.neutral == 0
        for i in 1:100
            (1, i) in entry.positions && continue
            @test MAGE.node_to_vector(child[1][i]) == MAGE.node_to_vector(genome[1][i])
        end
    end
end

@testset "8. Function 2 fallback after exactly 1000 steps" begin
    (; genome, arch, ml, shared) = cache_fixture(n=2)
    root = genome[1][2]
    ml[1].library[3:4] .= Ref(bundle_integer_basic[1])  # neither choice accepts Float64
    root[1].lowest_bound = 3  # restrict resampling to incompatible functions
    root[1].highest_bound = 4
    root[2].value = 1  # only the root is reachable
    MAGE.set_node_freeze_state(root[2])  # force an incompatible function on step one
    stats = goldman_mutation!(genome, 1, arch, ml, shared; mutate_inactive=false)
    @test stats == (active=1, neutral=0, skipped=0, fallbacks=1, steps=1000)
    @test root[1].value == 2 && goldman_valid(genome, arch, ml, shared)
end

@testset "Scalar SR output and fallback conventions" begin
    (; genome, arch, ml, shared) = goldman_sr(1)
    @test ml[1][1].name == :identity_float
    @test ml[1][2].name == :ret_1
    @test ml[1][2].fn() === 1.0
    node = genome[1][1]
    node[1].value = 2
    @test get_active_node_material(node, ml[1], genome, shared, arch) == [2]  # no connections read
end

@testset "9. Reproducible warm, missing and stale cache paths" begin
    Random.seed!(17)
    (; genome, arch, ml, shared) = goldman_sr(100)
    entry = goldman_entry(genome, arch, ml, shared)
    before = goldman_snapshot(genome)
    positions = copy(entry.positions)
    warm = copy_active_nodes!(ActiveNodeCacheEntry(), entry)
    stale = copy_active_nodes!(ActiveNodeCacheEntry(), entry)
    stale.layout[1] += 1
    empty!(stale.positions)  # a missed refresh would clamp the target to zero
    results = map((warm, nothing, stale)) do slot
        child = MAGE.pool_copy_genome(genome)
        Random.seed!(123)
        stats = goldman_mutation!(child, 1, arch, ml, shared; active_positions=slot)
        return stats, goldman_snapshot(child)
    end
    @test results[1] == results[2] == results[3]
    @test goldman_snapshot(genome) == before
    @test active_cache_matches(entry, genome) && entry.positions == positions
end

@testset "10. Redraws and shared input types" begin
    Random.seed!(42)
    (; genome, arch, ml, shared) = cache_fixture(typed=true, n=2)
    node = genome[2][1]
    node[1].highest_bound = 2  # toggle between integer identity and the input-free constant
    MAGE.set_node_freeze_state(node[2])
    material = get_active_node_material(node, ml[2], genome, shared, arch)
    @test MAGE._goldman_genes(node, genome, material) == [node[1]]
    @test node[3] ∉ MAGE._goldman_genes(node, genome, nothing)  # repair also ignores shared input types
    scratch = MAGE._goldman_scratch()
    for _ in 1:100
        before = MAGE.node_to_vector(node)
        @test MAGE._goldman_cascade!(node, ml[2], genome, arch, scratch) == (1, false, false)
        @test findall(MAGE.node_to_vector(node) .!= before) == [1]
    end
end

@testset "11. Failed repair restores frozen and single-valued functions" begin
    for frozen in (true, false)
        Random.seed!(17)
        (; genome, arch, ml, shared) = cache_fixture(typed=true, n=2)
        for output in genome.output_nodes
            output[2].value = 3  # keep one mutable Float64 root alongside the trapped integer root
        end
        MAGE.set_node_freeze_state(genome[1][1][2])  # the other root always succeeds in one function change
        node = genome[2][1]
        if frozen
            MAGE.set_node_freeze_state(node[1])
        else
            node[1].highest_bound = node[1].lowest_bound
        end
        before = MAGE.node_to_vector(node)  # only input 2 is valid, so repair can only recover the starting call
        logger = Test.TestLogger(min_level=Logging.Warn)
        skipped = 0
        for _ in 1:10
            child = MAGE.pool_copy_genome(genome)
            stats = with_logger(logger) do
                goldman_mutation!(child, 1, arch, ml, shared; mutate_inactive=false)
            end
            @test stats == (active=1, neutral=0, skipped=stats.skipped, fallbacks=0, steps=1000*stats.skipped+1)
            @test MAGE.node_to_vector(child[2][1]) == before  # includes the unread second slot
            skipped += stats.skipped
        end
        @test length(logger.logs) == skipped > 0
        @test all(log -> log.level == Logging.Warn && occursin(node.id, log.message), logger.logs)
    end
end

@testset "12. Parallel variation with one read-only parent" begin
    Random.seed!(22)
    (; genome, arch, ml, shared) = cache_fixture(typed=true, n=12)
    entry = goldman_entry(genome, arch, ml, shared)
    before = goldman_snapshot(genome)
    positions = copy(entry.positions)
    cache = ActiveNodeCache(512)
    valid = fill(false, 512)  # separate bytes avoid concurrent BitVector writes
    Threads.@threads for i in eachindex(valid)
        child = MAGE.pool_copy_genome(genome)
        slot = copy_active_nodes!(cache[i], entry)
        stats = goldman_mutation!(child, 2, arch, ml, shared; active_positions=slot, mutate_inactive=isodd(i))
        valid[i] = stats.active == 2 && !slot.valid && goldman_valid(child, arch, ml, shared)
    end
    @test all(valid)
    @test goldman_snapshot(genome) == before
    @test active_cache_matches(entry, genome) && entry.positions == positions
end
