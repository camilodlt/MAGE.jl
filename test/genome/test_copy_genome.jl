import MAGE: _copy_material, _mutable_objects!, AbstractOutputNode, get_sr_float_bundles

function copy_test_genome()
    n = CGPNode([123.0], 2, 1, 1)
    e = CGPElement(1, 10, 2, 1, 1, false, FUNCTION)
    e.value = 3
    n.node_material = NodeMaterial([e])
    o = OutputNode([4.0], 3, 2, 1)
    o.node_material = _copy_material(n.node_material)
    UTGenome([SingleGenome(2, [n])], AbstractOutputNode[o])
end

function copy_into_allocations(d, s)
    copy_into!(d, s)
    @allocated copy_into!(d, s)
end

@testset "owned pool storage" begin
    @test fieldnames(CGPElement) == (:lowest_bound, :highest_bound, :x_position,
        :x_real_position, :y_position, :is_freezed, :element_type, :value)
    for T in (CGPNode, OutputNode, ConstantNode)
        @test fieldnames(T) == (:node_material, :value, :x_position, :x_real_position, :y_position, :id)
    end
    @test fieldnames(SingleGenome) == (:starting_point, :chromosome)
    @test fieldnames(UTGenome) == (:genomes, :output_nodes)
    s = copy_test_genome()
    d = pool_copy_genome(s)
    node, material, element = d.genomes[1][1], d.genomes[1][1].node_material, d.genomes[1][1][1]
    s.genomes[1][1][1].is_freezed = true
    s.genomes[1][1][1].value = 7
    @test copy_into!(d, s) === d
    @test d.genomes[1][1] === node
    @test node.node_material === material
    @test node[1] === element
    @test node.value === nothing
    @test d.output_nodes[1].value === nothing
    @test element.value == 7 && element.is_freezed
    expected = invoke(Base.deepcopy_internal, Tuple{Any, IdDict}, s, IdDict())
    check_pool_copy(d, s, _mutable_objects!(IdDict{Any, Nothing}(), [s]), expected)
    copy_into_allocations(d, s)
    @test copy_into_allocations(d, s) == 0

    wide = pool_copy_genome(s; constants=true)
    copy_into_allocations(wide, s)
    @test copy_into_allocations(wide, s) == 0
    bits = pool_copy_genome(s; constants=true)
    bits.genomes[1].chromosome[1] = ConstantNode(1.5, 2, 1, 1)
    copy_into!(wide, bits)
    copy_into_allocations(wide, bits)
    @test copy_into_allocations(wide, bits) == 0
    copy_into!(wide, s)
    c = pool_copy_genome(s; constants=true)
    c.genomes[1].chromosome[1] = ConstantNode([1.0, 2.0], 2, 1, 1)
    @test copy_into!(wide, c) === wide
    @test wide.genomes[1][1] isa ConstantNode
    @test wide.genomes[1][1].value !== c.genomes[1][1].value
    @test wide.genomes[1][1].value[] !== c.genomes[1][1].value[]
    ref = wide.genomes[1][1].value
    c.genomes[1][1].value[][1] = 9.0
    copy_into!(wide, c)
    @test wide.genomes[1][1].value === ref
    @test ref[] == [9.0, 2.0]
    @test copy_into!(wide, s) === wide
    @test wide.genomes[1][1] isa CGPNode
    @test wide.genomes[1][1].value === nothing
    replacement = copy_into!(d, c)
    @test replacement !== d
    @test replacement.genomes[1][1] isa ConstantNode
    check_pool_copy(replacement, c, _mutable_objects!(IdDict{Any, Nothing}(), [c]),
                    invoke(Base.deepcopy_internal, Tuple{Any, IdDict}, c, IdDict()))
end

@testset "copy genome: real genomes" begin
    model_arch = modelArchitecture([Float64], [1], [Float64], [Float64], [1])
    ml = MetaLibrary([Library(get_sr_float_bundles())])
    node_config = nodeConfig(20, 1, 2, 1)
    _, genome = make_evolvable_utgenome(model_arch, ml, node_config)
    initialize_genome!(genome)
    # The fast copy equals deepcopy, shares nothing, and keeps aliasing.
    @test check_genome_copy(genome) === nothing
    # A pool genome overwritten from another genome ends up equal to a plain copy of it.
    _, other = make_evolvable_utgenome(model_arch, ml, node_config)
    initialize_genome!(other)
    pool = pool_copy_genome(genome)
    @test copy_into!(pool, other) === pool
    expected = invoke(Base.deepcopy_internal, Tuple{Any, IdDict}, other, IdDict())
    @test check_pool_copy(pool, other, _mutable_objects!(IdDict{Any, Nothing}(), [other]), expected) === nothing
end

@testset "copy genome: deepcopy switch" begin
    model_arch = modelArchitecture([Float64], [1], [Float64], [Float64], [1])
    ml = MetaLibrary([Library(get_sr_float_bundles())])
    _, genome = make_evolvable_utgenome(model_arch, ml, nodeConfig(10, 1, 2, 1))
    initialize_genome!(genome)
    try
        enable_fast_genome_copy!(true)
        fast = deepcopy(genome)
        enable_fast_genome_copy!(false)
        slow = deepcopy(genome)
        @test MAGE._same(fast, slow)
        @test fast !== genome
    finally
        enable_fast_genome_copy!(false)  # the switch is global: never leave it on for other tests
    end
end

@testset "copy genome: constants keep the Ref type of the source" begin
    for ref in (Ref{Float64}(3), Ref{Any}(3), Ref{Real}(2.5))
        node = ConstantNode(1.0, 1, 1, 1)
        node.value = ref  # `value::Ref` is abstract, so any Ref type is legal
        copied = MAGE._copy_node(node)
        @test typeof(copied.value) === typeof(ref)
        @test copied.value[] == ref[]
        @test copied.value !== ref
    end
end
