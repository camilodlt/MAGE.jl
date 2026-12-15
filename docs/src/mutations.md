```@meta
CurrentModule = MAGE
```

# Mutations

Each [`CGPElement`](@ref) carries bounds that keep connections feed-forward.
A draw within those bounds can still change which method matches a node's
inputs. The operators differ in which genes they redraw and how they
handle incompatible calls.

```@contents
Pages = ["mutations.md"]
Depth = 2
```

## Choosing an operator

| Operator | Callback | How much changes |
|:--|:--|:--|
| [`standard_mutate!`](@ref) | [`default_mutation_callback`](@ref) | each allele independently, with probability `mutation_rate` |
| [`numbered_mutation!`](@ref) | [`default_numbered_mutation_callback`](@ref) | a fixed number of *active* nodes |
| [`new_material_mutation!`](@ref) | [`default_numbered_new_material_mutation_callback`](@ref) | same, but retried until the program really differs |
| [`goldman_mutation!`](@ref) | direct call | up to `k` active mutations with cascading repair and optional neutral changes |
| [`free_mutate!`](@ref) | [`default_free_mutation_callback`](@ref) | as standard, without maintaining type-correctness |

The usual default is `new_material_mutation!`. A CGP mutation is often silent —
it lands on dormant material, or resamples a node to an equivalent one — and a
silent mutation costs a full evaluation while producing a duplicate of the
parent. Retrying until the *active* material changes spends the budget on
genuinely new programs.

Note the consequence for `mutation_rate`: the numbered operators read it as a
count, so a rate of `1.1` means "one node" and values above `1.0` are normal.

## Standard mutation

Per-allele mutation. Each element of each node is redrawn with probability
`run_config.mutation_rate`, and the node is then checked against its function so
that connexions still type-check.

```@autodocs
Modules = [MAGE]
Pages = ["mutations/standard_mutation.jl"]
```

## Numbered mutation

Instead of a probability per allele, a *number* of active nodes is sampled and
each is mutated. The amount of change per individual then does not drift as the
genome grows.

```@autodocs
Modules = [MAGE]
Pages = ["mutations/numbered_mutation.jl"]
```

## Goldman mutation

Goldman and Punch's single active mutation (2013) stops at the first active
change. Pass `k` to request more changes, up to the parent's active node
count. The same node can be picked again, even if the graph shrinks.

```julia
parent_entry = capture_active_nodes!(ActiveNodeCacheEntry(), parent, programs)
child = MAGE.pool_copy_genome(parent)
entry = copy_active_nodes!(ActiveNodeCacheEntry(), parent_entry)
stats = goldman_mutation!(child, k, arch, ml, shared_inputs; active_positions=entry)
```

Use the parent's evaluation decode for `programs`. Give each child its own
genome and entry. Omit `active_positions` to decode on demand. An invalid
entry or a layout mismatch also triggers a decode. Invalidate the entry
after any unrelated edit. With a warm entry, `k = 1` requires no decode.
For larger targets MAGE refreshes positions between active changes and
leaves the entry invalid after the final change.

Each pick draws a chromosome uniformly, then a node uniformly in that
chromosome. Inactive changes count as neutral. Set `mutate_inactive=false`
to sample only chromosomes with active nodes and only their active nodes.

Each step resamples one mutable gene from the function and the position
and type genes of inputs read by the most specific matching method.
Redraws continue until the chosen gene changes. Shared inputs never offer
a type gene. When no method matches, all input slots are candidates
for repair. Changes to slots that later become unused stay in the genome.
The cascade stops once the call is valid and its active material differs.
After 1,000 unsuccessful steps MAGE sets the function to index 2. Libraries
should provide a universally valid fallback there. An immutable function
gene prevents fallback. In that case MAGE restores the entire node, warns
once for that cascade and skips the pick.

The returned named tuple counts `active` and `neutral` mutations, `skipped`
picks (constants, immutable active parts or restored nodes), `fallbacks`
and total `steps`, including steps in restored cascades. Fallbacks also
count as active or neutral. Output nodes are excluded. Failing to reach
the target in 100,000 picks raises an error.

```@docs
goldman_mutation!
```

## New-material mutation

The numbered operator, retried per node until the node's decoded material
actually changes (up to 1000 attempts).

```@autodocs
Modules = [MAGE]
Pages = ["mutations/new_material_mutation.jl"]
```

## Free mutation

Mutation that does not maintain type-correctness. It must be paired with the
free decoder, [`default_free_decoding_callback`](@ref).

```@autodocs
Modules = [MAGE]
Pages = ["mutations/mt_mutation.jl"]
```

## Correcting a genome

Used after building a genome, and by [`correct_all_nodes_callback`](@ref)
whenever something upstream may have left a node inconsistent — a free
mutation, or a library swapped under an existing genome.

```@autodocs
Modules = [MAGE]
Pages = ["mutations/correct_all_nodes.jl"]
```

## Utilities

The building blocks the operators above are made of. `get_active_nodes` is also
what tells the search which part of a genome is expressed.

```@autodocs
Modules = [MAGE]
Pages = ["mutations/utils_mutation.jl"]
```

## Reusing active-node positions

An `ActiveNodeCache` stores the active-node positions for each population slot.
Capture positions from the decoded programs, copy them when copying a genome,
and invalidate the entry after every genome edit. A matching chromosome layout
alone does not prove that cached positions still describe the genome's contents.
Use separate caches for the two sides of a population pool; mutation scratch
and returned result vectors belong to their cache entry.

```@autodocs
Modules = [MAGE]
Pages = ["mutations/active_node_cache.jl"]
```
