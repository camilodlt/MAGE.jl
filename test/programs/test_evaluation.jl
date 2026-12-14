using MAGE, Test

@testset "Private reference state" begin
    genome, arch, ml, inputs, _ = _deterministic_program()
    decoded = MAGE.decode_with_output_nodes(genome, ml, arch, inputs)
    programs = MAGE.PopulationPrograms([decoded])
    state = MAGE._interpreter_state(programs, arch, ml)
    @test state.programs[1][1] !== decoded[1]
    @test MAGE._reference_sample!(state, (3, 12), nothing, 1) == [[5]]
    times = zeros(1, 1)
    @test MAGE._reference_sample!(state, (2, 2), times, 1) == [[2]]
    @test times[1] >= 0
    @test all(isnothing, _program_calling_node_values(state.programs[1]))
end
