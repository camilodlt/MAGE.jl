@testset "Operation Input Promise" begin
    input_nodes = [InputNode(value, pos, pos, 1) for (pos, value) in enumerate([10, 2])]
    shared_inputs = SharedInput(input_nodes)

    # Good Indexing on promise (first)
    @test begin
        promise = InputPromise(1)
        op = MAGE.OperationInput(promise, 1, Int)
        res = MAGE._extract_input_node_from_operationInput(shared_inputs, op)
        res !== nothing && res.value == 10
    end
    # Good Indexing on promise (second)
    @test begin
        promise = InputPromise(2)
        op = MAGE.OperationInput(promise, 1, Int)
        res = MAGE._extract_input_node_from_operationInput(shared_inputs, op)
        res !== nothing && res.value == 2
    end

    # Bad Indexing on promise
    @test begin
        promise = InputPromise(3)
        op = MAGE.OperationInput(promise, 1, Int)
        res = MAGE._extract_input_node_from_operationInput(shared_inputs, op)
        res === nothing
    end
end

@testset "Operation Input CGPNode" begin
    program_nodes = [CGPNode(1, 2, 1, 1), CGPNode(2, 3, 2, 1)]
    shared_inputs = SharedInput(InputNode[])
    @test begin
        op = MAGE.OperationInput(program_nodes[1], 1, Int)
        res = MAGE._extract_input_node_from_operationInput(shared_inputs, op)
        res isa CGPNode && res.value == 1
    end
end
