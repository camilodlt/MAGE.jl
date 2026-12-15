using Logging, MAGE, Random, Test

"""Compare compiled calls and their input references independently of copied genome objects."""
function active_count_program(genome, arch, ml, shared)
    programs = MAGE.decode_with_output_nodes(genome, ml, arch, shared)
    seq = MAGE.compile_program(programs, arch, ml)
    return [(step.node_key, step.display_name, step.inputs) for step in seq.steps]  # retain source coordinates even for identical subtrees
end

"""Snapshot all alleles, including dormant slots and the output."""
function active_count_genes(genome)
    return [MAGE.node_to_vector(node) for node in genome[1]], MAGE.node_to_vector(only(genome.output_nodes))
end

"""Check single active mutation and neutral drift on independent random scalar parents."""
function test_active_count_trials(arch, ml)
    observed = expected = variance = 0.0
    trials = 5000
    for _ in 1:trials
        shared, parent = make_evolvable_utgenome(arch, ml, nodeConfig(100, 1, 3, 10))
        with_logger(NullLogger()) do  # suppress two frozen-output messages per trial
            initialize_genome!(parent)
        end
        output = only(parent.output_nodes)
        output[2].value = output[2].highest_bound  # pin the output to the last node
        MAGE.set_node_freeze_state(output[2])
        mask = active_node_mask(parent, arch, ml)
        decoded = MAGE.decode_with_output_nodes(parent, ml, arch, shared)  # independent reachability oracle
        active = MAGE.get_active_nodes(decoded)
        @test findall(mask) == sort([node.x_real_position for node in active])
        child = MAGE.pool_copy_genome(parent)
        n, neutral = active_count_mutation!(child, mask, 1, arch, ml, shared)
        @test n == 1
        @test active_count_program(child, arch, ml, shared) != active_count_program(parent, arch, ml, shared)
        @test MAGE.node_to_vector(only(child.output_nodes)) == MAGE.node_to_vector(output)
        differences = 0
        for node in active
            after = child[1][node.x_real_position]
            fn = ml[1][node[1].value].fn
            arity = which(fn, Tuple{Float64,Float64,Float64}).nargs - 2  # independent parent signature
            for j in 1:length(node)
                node[j].value == after[j].value && continue
                differences += 1
                @test j == 1 || (iseven(j) && j ÷ 2 <= arity)  # exclude unused connections and types
            end
        end
        @test differences == 1
        ratio = 100 / length(active)  # inverse hit probability varies by parent
        observed += neutral
        expected += ratio - 1
        variance += ratio * (ratio - 1)  # variance of failures before the first active draw
    end
    @info "Neutral mutations" trials mean=observed/trials expected=expected/trials stderr=sqrt(variance)/trials
    @test abs(observed - expected) < 5 * sqrt(variance)  # allow five standard errors for random draws
end

@testset "Active-count mutation" begin
    Random.seed!(123)
    arch = modelArchitecture(fill(Float64, 10), ones(Int, 10), [Float64], [Float64], [1])
    ml = MetaLibrary([Library(MAGE.get_scalar_sr_bundles())])
    test_active_count_trials(arch, ml)

    shared, parent = make_evolvable_utgenome(arch, ml, nodeConfig(100, 1, 3, 10))
    initialize_genome!(parent)
    MAGE.fix_all_output_nodes!(parent)
    for i in 98:100
        parent[1][i][1].value = 1  # unary identity makes the active set exactly three nodes
        parent[1][i][2].value = i == 98 ? 1 : 10 + i - 1  # follow the previous node down to input one
    end
    mask = active_node_mask(parent, arch, ml)
    @test findall(mask) == [98, 99, 100]
    before = active_count_genes(parent)
    elite = MAGE.pool_copy_genome(parent)
    for k in (1, 2, 3, 4), seed in 1:100
        child = MAGE.pool_copy_genome(parent)
        Random.seed!(seed)
        counts = active_count_mutation!(child, mask, k, arch, ml, shared)
        @test first(counts) == min(k, 3)
        @test sum(parent[1][i][j].value != child[1][i][j].value for i in 98:100, j in 1:7) == first(counts)
        replay = MAGE.pool_copy_genome(parent)
        Random.seed!(seed)
        @test active_count_mutation!(replay, k, arch, ml, shared) == counts  # computing the mask consumes no RNG
        @test active_count_genes(child) == active_count_genes(replay)
    end
    @test active_count_genes(parent) == before == active_count_genes(elite)
    @test findall(mask) == [98, 99, 100]
    @test_throws ArgumentError active_count_mutation!(parent, mask, 0, arch, ml, shared)
    for i in 98:100, j in 1:2
        MAGE.set_node_freeze_state(parent[1][i][j])  # make all active alleles immutable
    end
    @test_throws ErrorException active_count_mutation!(parent, mask, 1, arch, ml, shared)
end

include("../programs/fixtures/decode_helpers.jl")  # reuse the mixed Float64/Int decoder fixture

"""Compare every chromosome with decoded operations and check all changed alleles."""
function test_typed_active_counts()
    (; arch, ml, shared) = cache_fixture(typed=true, n=12)
    for trial in 1:2500
        _, parent = make_evolvable_utgenome(arch, ml, nodeConfig(12, 1, 2, 2))
        initialize_genome!(parent)
        correct_all_nodes!(parent, arch, ml, shared)  # random typed calls must be valid before mutation
        for (out, x) in zip(parent.output_nodes, (14, 14, 13))
            out[2].value = x  # three distinct roots across the two chromosomes
        end
        cross = parent[2][12]
        cross[1].value = 3  # number_sum accepts Float64 and Int in the integer library
        cross[2].value = 12  # the tenth Float64 node is reachable across chromosomes
        cross[3].value = 1
        MAGE.set_node_freeze_state(cross[2])
        cross[4].lowest_bound = cross[4].highest_bound = cross[4].value  # immutable even though unfrozen

        programs = MAGE.decode_with_output_nodes(parent, ml, arch, shared)
        active = MAGE.get_active_nodes(programs)
        expected = [falses(12), falses(12)]
        for node in active
            expected[node.y_position][node.x_real_position] = true
        end
        mask = active_node_mask(parent, arch, ml)
        @test mask == expected
        @test mask[1][10]
        child = MAGE.pool_copy_genome(parent)
        k = mod1(trial, 3)
        n, _ = active_count_mutation!(child, mask, k, arch, ml, shared)
        @test n == k
        @test active_count_program(child, arch, ml, shared) != active_count_program(parent, arch, ml, shared)
        @test MAGE.node_to_vector.(child.output_nodes) == MAGE.node_to_vector.(parent.output_nodes)
        differences = 0
        for row in 1:2, i in 1:12
            node = parent[row][i]
            for j in 1:length(node)
                gene = node[j]
                gene.value == child[row][i][j].value && continue
                @test !gene.is_freezed && gene.lowest_bound < gene.highest_bound
                @test j == 1 || iseven(j)  # type genes never participate
                differences += expected[row][i]
            end
        end
        @test differences == k
    end
end

@testset "Typed active-count mutation" begin
    Random.seed!(918)
    with_logger(NullLogger()) do  # initialization logs every frozen output
        test_typed_active_counts()
    end
end

@testset "Unequal row lengths and discarded draws" begin
    (; arch, ml, shared, genome) = cache_fixture(typed=true, n=3)
    resize!(genome[1].chromosome, 1)  # one Float64 node and three integer nodes
    for output in genome.output_nodes
        output[2].value = output.y_position == 1 ? 3 : 5
    end
    for (row, chromosome) in enumerate(genome.genomes), (i, node) in enumerate(chromosome.chromosome)
        node[1].value = 1  # identity makes every node reachable through its own row
        node[1].highest_bound = 2  # both libraries offer a zero-argument constant as the other choice
        node[2].value = i == 1 ? row : i + 1
        node[3].value = row
        node[5].value = row  # dormant slots must also point into an existing chromosome
        MAGE.set_node_freeze_state(node[2])
    end
    mask = active_node_mask(genome, arch, ml)
    @test mask == [trues(1), trues(3)]
    first_row = 0
    for _ in 1:4000
        child = MAGE.pool_copy_genome(genome)
        @test active_count_mutation!(child, mask, 1, arch, ml, shared) == (1, 0)
        first_row += child[1][1][1].value == 2
    end
    @test 850 < first_row < 1150  # one in four nodes, with equal rejection probability on both rows

    genome.output_nodes[2][2].value = 2  # leave all integer nodes dormant
    for node in genome[2]
        node[1].highest_bound = 1  # single-valued function and frozen connection cannot count as drift
    end
    for _ in 1:100
        child = MAGE.pool_copy_genome(genome)
        @test active_count_mutation!(child, 3, arch, ml, shared) == (1, 0)
        @test child[1][1][1].value == 2
    end
end

"""Read only the first slot when dispatch selects a floating-point source."""
active_count_dispatch(x::Float64, rest...) = x
"""Read two slots when the same function receives an integer first."""
active_count_dispatch(x::Int, y::Float64, rest...) = x + y

@testset "Arity follows input types and library edits" begin
    arch = modelArchitecture([Float64, Int], [1, 1], [Float64], [Float64], [1])
    bundle = MAGE.FunctionBundle(() -> 0.0)
    MAGE.append_method!(bundle, active_count_dispatch)
    ml = MetaLibrary([Library([bundle])])
    shared, genome = make_evolvable_utgenome(arch, ml, nodeConfig(2, 1, 5, 2))
    initialize_genome!(genome)
    genome.output_nodes[1][2].value = 4
    genome[1][1][2].value = 1
    genome[1][2][4].value = 3  # only the binary method reads the first genome node
    for input in (1, 2, 1, 2)
        genome[1][2][2].value = input
        mask = active_node_mask(genome, arch, ml)
        @test mask isa BitVector
        @test mask == [input == 2, true]
        @test count(mask) == length(MAGE.get_active_nodes(MAGE.decode_with_output_nodes(genome, ml, arch, shared)))
    end
    ml[1].library[1] = bundle_float_basic[2]  # a zero-argument output now reads no genome nodes
    MAGE.bump_library_decode_version!()
    @test !any(active_node_mask(genome, arch, ml))
    @test active_count_mutation!(genome, 1, arch, ml, shared) == (0, 0)
end
