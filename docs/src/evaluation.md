# Population evaluation

Start with `prepare_population(programs, arch, ml)` once per generation.
The default **compiled evaluator** merges equivalent steps and proves each
return type. It uses tiles for scalar runs and evaluates one sample at a time
when any input or chromosome type is non-bits, including images. Type proof
failures throw `TypedEvaluationError` with the offending step.

## A complete scalar example

```@example evaluation
using MAGE, Random
Random.seed!(17)
arch = modelArchitecture([Float64, Float64], [1, 1], [Float64], [Float64], [1])
ml = MetaLibrary([Library(MAGE.get_scalar_sr_bundles())])
inputs, genome = make_evolvable_utgenome(arch, ml, nodeConfig(12, 1, 2, 2))
initialize_genome!(genome)
correct_all_nodes!(genome, arch, ml, inputs)
decoded = MAGE.decode_with_output_nodes(genome, ml, arch, inputs)
programs = MAGE.PopulationPrograms([decoded, decoded])
samples = [(3.0, 4.0), (-0.0, 2.0), (1.0, -2.0)]

prepared = prepare_population(programs, arch, ml)
predictions = zeros(length(programs), length(samples))
evaluate_population!(predictions, prepared, samples)
```

Keep the decoded programs, wrappers and architecture unchanged while using
`prepared`. Reuse it for new samples and prepare again after mutation.
Each sample is a tuple in input order. Its element types must match the
architecture exactly.

## Choosing an evaluator

Pass the strategy as the first argument to `prepare_population`.

| Strategy | Use |
|:--|:--|
| `CompiledEvaluator()` (default) | Typed population prediction. Select `engine=:per_sample` or `:tiled` to force a particular engine. |
| `SREvaluator(batch_size=128)` | Scalar symbolic regression with exactly one Float64 output. Writes directly to a single matrix. |
| `SequentialEvaluator()` | Generic graph execution, including functions without a type proof. |
| `InterpreterEvaluator()` | Reference execution of decoded individuals with private node values. |

Graph strategies accept `merge=false` to run a separate graph for each
individual. This preserves reuse within each graph. The interpreter ignores
the merge option.

```@example evaluation
sr = prepare_population(SREvaluator(), programs, arch, ml)
evaluate_population(sr, samples)  # allocate a Float64 matrix
check(sr, samples)                # compare with the original interpreter
```

Use `check=true` on either in-place call to verify results already computed.
The comparison preserves the bits of numeric values, including signed zeros,
and compares images pixel by pixel. A mismatch reports the individual, output
position and sample. Checks assume deterministic functions.

## Images and multiple outputs

Allocate a tuple of matrices in program output order. Each individual must
have the same types at those positions. For a program returning an image
and an integer, the call looks like this.

```julia
shape = (length(programs), length(samples))
outputs = (Matrix{ImageType}(undef, shape), Matrix{Int}(undef, shape))
evaluate_population!(outputs, prepared, samples)
image = outputs[1][individual, sample]
count = outputs[2][individual, sample]
```

Returned images are snapshots. Later evaluations can reuse working buffers
without changing them. See [Typed population evaluation](typed_population_engines.md)
for type proofs, buffer allocation and the lower-level graph API.

## Recording steps

```@example evaluation
trace = StepValues(StepSelection(types=[Float64]))
evaluate_population!(nothing, prepared, samples; step_values=trace)
id = trace.ids[Float64][1]
values = trace.values[Float64][1, :]
addresses = trace.origins[id]
i, position = first(addresses)
node = original_node(prepared, i, position)
(values, addresses, node.y_position)
```

Use `StepValues()` for all steps. A selection takes the union of the supplied
filters. `types=[Float64, Int]` matches exact types, `chromosomes=[2]` matches
a node's `y_position`, and `steps=[1, 3]` or `steps=[(2, 1)]` selects global ids
or (individual, local position) pairs. Rows are in ascending global id order
within each type. Selecting a shared step retains **all** its origins.
Reusing a recorder replaces its tables. Selecting every image can be costly.

Local positions follow sequential program order, including constants at
first use and one entry for a node reused by multiple outputs. Different
nodes computing the same value keep separate positions. The merged graph's
`individual_local_steps[i][position]` gives the global id, and
`step_origins(graph, id)` lists all positions. For independent graphs,
global ids concatenate the graphs in individual order. The interpreter
numbers local nodes consecutively across individuals and reads values before
reset. Use local addresses to compare across strategies.

## Tasks and timing

```@example evaluation
times = similar(predictions)
evaluate_population_threaded!(predictions, prepared, samples;
    individual_times=times, check=true)
```

Use a prepared generation from one caller at a time. The threaded call
lends private state to each worker and queues contiguous sample ranges.
Tiled work splits at tile boundaries. The first call creates extra worker
states on demand. Subsequent calls reuse them. Set `tasks` to override the
default Julia thread count. Use thread-safe primitives, read-only inputs
and independent destination matrices. Keep BLAS and OpenMP at one thread.

`individual_times[i, j]` is in seconds. Graph engines charge each distinct
shared step once to every individual using it. Tile time is divided by the
number of live samples. The interpreter measures the individual call.
For warmed preparation and evaluation timings run
`julia --project=. -t1 validation/evaluators_benchmark.jl`.

## API

```@docs
MAGE.PopulationEvaluator
MAGE.CompiledEvaluator
MAGE.SREvaluator
MAGE.SequentialEvaluator
MAGE.InterpreterEvaluator
MAGE.prepare_population
MAGE.evaluate_population!
MAGE.evaluate_population
MAGE.evaluate_population_threaded!
MAGE.check
MAGE.StepSelection
MAGE.StepValues
MAGE.original_node
MAGE.step_origins
```
