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
