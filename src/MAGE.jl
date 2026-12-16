__precompile__()
module MAGE

    const CONSTRAINED::Ref{Bool} = Ref{Bool}()
    const MIN_INT::Ref{Int} = Ref{Int}()
    const MAX_INT::Ref{Int} = Ref{Int}()
    const MIN_FLOAT::Ref{Int} = Ref{Int}()
    const MAX_FLOAT::Ref{Int} = Ref{Int}()

    const NANO_ARRAY::Ref{Int} = Ref{Int}()
    const SMALL_ARRAY::Ref{Int} = Ref{Int}()
    const BIG_ARRAY::Ref{Int} = Ref{Int}()

    const SAFE_CALL::Ref{Bool} = Ref{Bool}()
    using Term
    import DataStructures: OrderedDict
    import DuckDB
    import SearchNetworks as sn
    using Dates
    using ErrorTypes
    using ErrorTypes: ResultConstructor
    using DataFlowTasks
    using Logging
    using LinearAlgebra
    using StatsBase
    using Random
    using Graphs
    using MetaGraphsNext
    using JLD2
    using GraphvizDotLang
    import Downloads

    using TimerOutputs
    const debuglogger = ConsoleLogger(stderr, right_justify = 10)
    global_logger(debuglogger)
    const to = TimerOutput()

    function __init__()
        global CONSTRAINED
        global MIN_INT, MAX_INT
        global MIN_FLOAT, MAX_FLOAT
        global NANO_ARRAY, SMALL_ARRAY, BIG_ARRAY
        global SAFE_CALL
        global to

        CONSTRAINED[] = get(ENV, "MAGE_CONSTRAINED", "") == "yes"
        MIN_INT[] = parse(Int, get(ENV, "MAGE_MIN_INT", "-1000"))
        MAX_INT[] = parse(Int, get(ENV, "MAGE_MAX_INT", "1000"))
        MIN_FLOAT[] = parse(Int, get(ENV, "MAGE_MIN_FLOAT", "-1000"))
        MAX_FLOAT[] = parse(Int, get(ENV, "MAGE_MAX_FLOAT", "1000"))

        NANO_ARRAY[] = parse(Int, get(ENV, "MAGE_NANO_ARRAY", "100"))
        SMALL_ARRAY[] = parse(Int, get(ENV, "MAGE_SMALL_ARRAY", "1000"))
        BIG_ARRAY[] = parse(Int, get(ENV, "MAGE_BIG_ARRAY", "10000"))

        SAFE_CALL[] = get(ENV, "MAGE_SAFE_CALL", "") == "yes"

        # @show CONSTRAINED[]
        # @show MIN_INT[]
        # @show MAX_INT[]

        # @show NANO_ARRAY[]
        # @show SMALL_ARRAY[]
        # @show BIG_ARRAY[]

        # @show SAFE_CALL[]

        # TIMER
        return reset_timer!(to)
    end
    function show_constants_module()
        global CONSTRAINED
        global MIN_INT, MAX_INT
        global MIN_FLOAT, MAX_FLOAT
        global NANO_ARRAY, SMALL_ARRAY, BIG_ARRAY
        global SAFE_CALL
        global to

        @show CONSTRAINED[]
        @show MIN_INT[]
        @show MAX_INT[]

        @show NANO_ARRAY[]
        @show SMALL_ARRAY[]
        @show BIG_ARRAY[]

        return @show SAFE_CALL[]

    end

    # Callbacks fns
    abstract type AbstractCallable end
    FN_TYPE = Tuple{Vararg{T where {T <: Union{Symbol, <:AbstractCallable, <:Function}}}}
    Mandatory_FN = FN_TYPE
    Optional_FN = Union{Nothing, FN_TYPE}

    include("element_nodes/element_nodes.jl")

    export CGPElement, AbstractElement
    export FUNCTION, CONNEXION, PARAMETER, TYPE, INPUT, OUTPUT
    export NodeElementTypes
    export get_node_element_value
    export set_node_lowest_bound
    export set_node_highest_bound
    export set_node_position
    export set_node_freeze_state
    export set_node_unfreeze_state
    export set_node_element_type

    include("element_nodes/random_from_node_element.jl")
    export random_element_value
    export initialize_node_element!
    include("nodes/nodes.jl")
    export initialize_node!
    export node_to_vector
    include("nodes/make_node.jl")
    export make_output_node
    export make_evolvable_node
    export NodeMaterial
    export AbstractNode, InputNode, OutputNode, CGPNode
    export reset_node_value!, set_node_value!, get_node_value
    # export initialize, get_node_id
    export extract_connexions_types_from_node,
        extract_connexions_from_node, extract_function_from_node
    export set_node_element_value!
    export extract_parameters_from_node

    # Cache Config for function wrappers
    include("libraries/cache.jl")

    # Callable types and the applicability cache states
    include("libraries/function_types.jl")

    # CONFIG
    include("config/config.jl")
    export AbstractRunConf, runConf, RunConfGA
    export modelArchitecture
    export nodeConfig

    # FN RELATED
    include("libraries/function.jl")
    include("libraries/decode_version.jl")
    include("libraries/bundle.jl")
    include("libraries/exercise.jl")
    export exercise_library, image_library_examples
    include("libraries/methods_table.jl")
    include("libraries/meta_library.jl")
    export FunctionWrapper
    export FunctionBundle
    export safe_call
    export add_bundle_to_library!
    export unpack_bundles_in_library!
    export list_functions_names
    export print_function_table
    export write_function_table
    export update_caster!
    export update_fallback!
    export build_methods_table!

    export Library
    export MetaLibrary

    # GENOME
    include("genome/genome.jl")
    export SharedInput
    export SingleGenome
    export UTGenome

    include("genome/make_genome.jl")

    export make_evolvable_utgenome
    export make_evolvable_single_genome
    include("genome/utils_genome.jl")
    export initialize_genome!
    export reset_genome!

    include("genome/copy_genome.jl")
    export fast_copy_genome, enable_fast_genome_copy!
    export pool_copy_genome, copy_into!, reset_pool_runtime!
    export check_genome_copy, check_pool_copy

    # POPULATION
    include("population/population.jl")
    export Population

    # METRICS
    include("metrics_trackers/individual_loss_tracker.jl")
    export IndividualLossTracker, IndividualLossTrackerMT

    # PROGRAMS
    include("programs/programs.jl")
    include("programs/decode.jl")
    # Retired (2026-12-16): superseded by MetaLibraryMethodsTable + single-pass decode.
    # include("programs/node_decode_table.jl")
    # export NodeDecodeTable, node_decode_stats, clear!
    export library_decode_version, bump_library_decode_version!
    include("programs/free_decode.jl")
    include("programs/compile/compile_program.jl")
    include("programs/compile/population_sequential_program.jl")
    include("programs/evaluation/evaluation.jl")
    include("programs/evaluation/interpreter.jl")
    include("programs/evaluation/sequential.jl")
    include("programs/evaluation/typed_buffers.jl")
    include("programs/evaluation/typed.jl")
    include("programs/evaluation/typed_tiled.jl")
    include("programs/evaluation/typed_per_sample.jl")
    include("programs/evaluation/steps.jl")
    include("programs/evaluation/check.jl")
    include("programs/evaluation/threading.jl")
    export evaluate_population_threaded!
    export PopulationEvaluator, CompiledEvaluator, SREvaluator, SequentialEvaluator, InterpreterEvaluator
    export prepare_population, evaluate_population!, evaluate_population, check, StepSelection, StepValues
    export evaluate_population_into!, TypedEvaluator, BufferPool, TypedEvaluationError

    export InputPromise, OperationInput, Operation, Program
    export SequentialProgram, SequentialCallStep, SequentialConstantStep, SequentialOutput
    export SequentialProgramInputRef, SequentialTmpRef, NoTypeAssertion
    export PopulationSequentialProgram, PopulationSequentialWorkspace
    export evaluate_population_sequential_program
    export step_origins, original_node
    export evaluate_population_sequential_program_with_time
    export evaluate_population_sequential_program_on_samples
    export compile_program, sequential_source
    export replace_shared_inputs!
    # MUTATIONS
    include("mutations/utils_mutation.jl")
    export where_to_mutate
    export mutate_per_allele!
    export mutate_one_element_from_node!
    export get_active_nodes
    export get_active_node_material

    include("mutations/correct_all_nodes.jl")
    export correct_all_nodes!
    include("mutations/standard_mutation.jl")
    export standard_mutate!
    include("mutations/mt_mutation.jl")
    export free_mutate!
    include("mutations/numbered_mutation.jl")
    export numbered_mutation!
    include("mutations/decreasing_mutation.jl")
    include("mutations/active_node_cache.jl")
    export ActiveNodeCache, ActiveNodeCacheEntry, capture_active_nodes!, copy_active_nodes!,
        invalidate_active_nodes!, active_cache_matches, check_active_nodes
    include("mutations/new_material_mutation.jl")
    export new_material_mutation!
    include("mutations/goldman_mutation.jl")
    export goldman_mutation!


    # IMAGE UTILS
    include("libraries/image/image_utils.jl")
    include("libraries/image/image_buffers.jl")
    include("libraries/image/pooling_common.jl")
    include("libraries/image/image_pool.jl")
    include("libraries/image/image_pooler.jl")

    # FUNCTIONS

    # Libraries

    # -- Caster
    include("libraries/casters.jl")
    export listinteger_caster
    export listfloat_caster
    export float_caster
    export integer_caster
    export string_caster


    # -- Element
    include("libraries/bool/basic_bool.jl")
    import .bool_basic: bundle_bool_basic
    export bundle_bool_basic

    # -- Element
    include("libraries/element/pick_element.jl")
    import .element_pick: bundle_element_pick
    export bundle_element_pick

    include("libraries/element/conditional.jl")
    import .element_conditional: bundle_element_conditional
    export bundle_element_conditional
    import .element_conditional: bundle_element_conditional_factory
    export bundle_element_conditional_factory

    # -- String
    include("libraries/string/grep.jl")
    import .str_grep: bundle_string_grep
    export bundle_string_grep

    include("libraries/string/paste.jl")
    import .str_paste: bundle_string_paste
    export bundle_string_paste

    import .str_paste: bundle_string_concat_list_string
    export bundle_string_concat_list_string

    include("libraries/string/conditional.jl")
    import .str_conditional: bundle_string_conditional
    export bundle_string_conditional

    include("libraries/string/caps.jl")
    import .str_caps: bundle_string_caps
    export bundle_string_caps

    include("libraries/string/basic.jl")
    import .str_basic: bundle_string_basic
    export bundle_string_basic

    include("libraries/string/parse.jl")
    import .str_parse: bundle_string_parse
    export bundle_string_parse

    # -- List Generic

    include("libraries/list_generic/basic.jl")
    import .listgeneric_basic: bundle_listgeneric_basic, bundle_listgeneric_basic_factory
    export bundle_listgeneric_basic
    export bundle_listgeneric_basic_factory

    include("libraries/list_generic/subset.jl")
    import .listgeneric_subset: bundle_listgeneric_subset, bundle_listgeneric_subset_factory
    export bundle_listgeneric_subset
    export bundle_listgeneric_subset_factory

    include("libraries/list_generic/make_lists.jl")
    import .listgeneric_makelist:
        bundle_listgeneric_makelist, bundle_listgeneric_makelist_factory
    export bundle_listgeneric_makelist
    export bundle_listgeneric_makelist_factory

    include("libraries/list_generic/list_concat.jl")
    import .listgeneric_concat: bundle_listgeneric_concat, bundle_listgeneric_concat_factory
    export bundle_listgeneric_concat
    export bundle_listgeneric_concat_factory

    include("libraries/list_generic/set.jl")
    import .listgeneric_set: bundle_listgeneric_set, bundle_listgeneric_set_factory
    export bundle_listgeneric_set
    export bundle_listgeneric_set_factory

    include("libraries/list_generic/where.jl")
    import .listgeneric_where: bundle_listgeneric_where, bundle_listgeneric_where_factory
    export bundle_listgeneric_where
    export bundle_listgeneric_where_factory

    include("libraries/list_generic/utils.jl")
    import .listgeneric_utils: bundle_listgeneric_utils, bundle_listgeneric_utils_factory
    export bundle_listgeneric_utils
    export bundle_listgeneric_utils_factory

    # -- List Number

    include("libraries/list_number/arithmetic.jl")
    import .listnumber_arithmetic: bundle_listnumber_arithmetic
    export bundle_listnumber_arithmetic

    include("libraries/list_number/algebraic.jl")
    import .listnumber_algebraic: bundle_listnumber_algebraic
    export bundle_listnumber_algebraic

    include("libraries/list_number/recursive.jl")
    import .listnumber_recursive: bundle_listnumber_recursive
    export bundle_listnumber_recursive

    include("libraries/list_number/from_tuples.jl")
    import .listnumber_vectuples: bundle_listnumber_vectuples
    export bundle_listnumber_vectuples

    include("libraries/list_number/basic.jl")
    import .listnumber_basic: bundle_listnumber_basic
    export bundle_listnumber_basic

    # -- List Integer
    include("libraries/list_integer/is_conditions.jl")
    import .listinteger_iscond: bundle_listinteger_iscond
    export bundle_listinteger_iscond

    include("libraries/list_integer/string.jl")
    import .listinteger_string: bundle_listinteger_string
    export bundle_listinteger_string

    include("libraries/list_integer/primes.jl")
    import .listinteger_primes: bundle_listinteger_primes
    export bundle_listinteger_primes

    # -- List String
    include("libraries/list_string/split.jl")
    import .liststring_split: bundle_liststring_split
    export bundle_liststring_split

    include("libraries/list_string/caps.jl")
    import .liststring_caps: bundle_liststring_caps
    export bundle_liststring_caps

    include("libraries/list_string/broadcast.jl")
    import .liststring_broadcast: bundle_liststring_broadcast
    export bundle_liststring_broadcast

    # -- List Tuple
    include("libraries/list_tuple/combinatorics.jl")
    import .listtuple_combinatorics:
        bundle_listtuple_combinatorics, bundle_listtuple_combinatorics_factory
    export bundle_listtuple_combinatorics
    export bundle_listtuple_combinatorics_factory

    include("libraries/list_tuple/mappings.jl")
    import .listtuple_mappings: bundle_listtuple_mappings, bundle_listtuple_mappings_factory
    export bundle_listtuple_mappings
    export bundle_listtuple_mappings_factory

    # -- Number

    include("libraries/number/arithmetic.jl")
    import .number_arithmetic: bundle_number_arithmetic, bundle_number_arithmetic_sr
    export bundle_number_arithmetic, bundle_number_arithmetic_sr

    include("libraries/number/reduce.jl")
    import .number_reduce: bundle_number_reduce
    export bundle_number_reduce

    include("libraries/number/reduce_from_img.jl")
    import .number_reduceFromImg: bundle_number_reduceFromImg
    export bundle_number_reduceFromImg
    import .number_reduceFromImg: bundle_number_coordinatesFromImg
    export bundle_number_coordinatesFromImg
    import .number_reduceFromImg: bundle_number_relativeCoordinatesFromImg
    export bundle_number_relativeCoordinatesFromImg

    include("libraries/image2D/object_common.jl")
    include("libraries/number/locate_from_img.jl")
    import .number_locateFromImg: bundle_number_locateFromImg
    export bundle_number_locateFromImg
    include("libraries/number/object_from_img.jl")
    import .number_objectFromImg:
        bundle_number_objectLocateFromImg,
        bundle_number_objectDescribeFromImg
    export bundle_number_objectLocateFromImg,
        bundle_number_objectDescribeFromImg
    include("libraries/number/decision.jl")
    import .number_decision: bundle_number_decision, bundle_number_motion
    export bundle_number_decision, bundle_number_motion
    include("libraries/number/intensity_stats_from_img.jl")
    import .number_intensityStatsFromImg: bundle_number_intensityStatsFromImg
    export bundle_number_intensityStatsFromImg
    include("libraries/number/shape_from_img.jl")
    import .number_shapeFromImg: bundle_number_shapeFromImg, bundle_number_objectStatsFromImg
    export bundle_number_shapeFromImg, bundle_number_objectStatsFromImg
    include("libraries/number/granulometry_from_img.jl")
    import .number_granulometryFromImg: bundle_number_granulometryFromImg
    export bundle_number_granulometryFromImg
    include("libraries/number/similarity_from_img.jl")
    import .number_similarityFromImg:
        bundle_number_similarityFromImg,
        bundle_number_similarityNDFromImg, bundle_number_similarity2DFromImg,
        bundle_number_templateFromImg
    export bundle_number_similarityFromImg,
        bundle_number_similarityNDFromImg, bundle_number_similarity2DFromImg,
        bundle_number_templateFromImg

    include("libraries/number/img_region_common.jl")
    include("libraries/number/region_from_img.jl")
    import .number_regionFromImg: bundle_number_regionFromImg
    export bundle_number_regionFromImg
    include("libraries/number/haar_from_img.jl")
    import .number_haarFromImg: bundle_number_haarFromImg
    export bundle_number_haarFromImg

    include("libraries/number/transcendental.jl")
    import .number_transcendental: bundle_number_transcendental, bundle_number_transcendental_sr
    export bundle_number_transcendental, bundle_number_transcendental_sr

    # --- FLOAT

    include("libraries/float/basic_float.jl")
    import .float_basic: bundle_float_basic
    export bundle_float_basic

    include("libraries/float/GLCM.jl")
    import .experimental_GLCM: experimental_bundle_float_glcm_factory
    export experimental_bundle_float_glcm_factory

    include("libraries/float/image_graph.jl")
    import .imagegraph_basic: bundle_float_imagegraph
    export bundle_float_imagegraph

    # -- INTEGER

    include("libraries/integer/basic_integer.jl")
    import .integer_basic: bundle_integer_basic
    export bundle_integer_basic

    include("libraries/integer/find.jl")
    import .integer_find: bundle_integer_find
    export bundle_integer_find

    include("libraries/integer/modulo.jl")
    import .integer_modulo: bundle_integer_modulo
    export bundle_integer_modulo

    include("libraries/integer/cond.jl")
    import .integer_cond: bundle_integer_cond
    export bundle_integer_cond

    # 2D IMAGES Basic #

    export SImageND, SizedImage, SizedImage2D, SizedImage3D
    export SImage2D, SImage3D
    export BinaryPixel, SegmentPixel, IntensityPixel

    # RGB IMAGE -> 2D INTENSITY COLOR STATISTICS
    include("libraries/image3D/color_statistics_rgb.jl")
    import .image3D_color_statistics_rgb:
        bundle_image2DIntensity_color_statistics_rgb_factory
    export bundle_image2DIntensity_color_statistics_rgb_factory

    include("libraries/image3D/mask_rgb.jl")
    import .image3D_rgb: bundle_image3DIntensity_rgb_factory
    export bundle_image3DIntensity_rgb_factory

    include("libraries/image3D/spatial_rgb.jl")
    import .image3D_spatial_rgb: bundle_image3DIntensity_spatial_rgb_factory
    export bundle_image3DIntensity_spatial_rgb_factory

    include("libraries/image3D/composition_rgb.jl")
    import .image3D_rgb_composition: bundle_image3DIntensity_rgb_composition_factory
    export bundle_image3DIntensity_rgb_composition_factory

    include("libraries/image2D/basic_image2D.jl")
    import .image2D_basic:
        bundle_image2DIntensity_basic_factory,
        bundle_image2DBinary_basic_factory,
        bundle_image2DSegment_basic_factory
    export bundle_image2DIntensity_basic_factory,
        bundle_image2DBinary_basic_factory, bundle_image2DSegment_basic_factory

    # 2D IMAGES Pooling
    import .image_pool:
        bundle_image2DIntensity_pool_factory,
        bundle_image2DBinary_pool_factory,
        bundle_image2DSegment_pool_factory
    export bundle_image2DIntensity_pool_factory,
        bundle_image2DBinary_pool_factory,
        bundle_image2DSegment_pool_factory

    # 2D IMAGES Sliding Poolers
    import .image_pooler:
        bundle_image2DIntensity_pooler_factory,
        bundle_image2DBinary_pooler_factory,
        bundle_image2DSegment_pooler_factory
    export bundle_image2DIntensity_pooler_factory,
        bundle_image2DBinary_pooler_factory,
        bundle_image2DSegment_pooler_factory

    # 2D IMAGES Morph
    include("libraries/image2D/morph_image2D.jl")
    import .image2D_morph: bundle_image2DIntensity_morph_factory, bundle_image2DBinary_morph_factory
    export bundle_image2DIntensity_morph_factory, bundle_image2DBinary_morph_factory

    # 2D IMAGES Binarize
    include("libraries/image2D/binarize_image2D.jl")
    import .image2D_binarize: bundle_image2DBinary_binarize_factory
    export bundle_image2DBinary_binarize_factory

    # 2D IMAGES Arithmetic
    include("libraries/image2D/arithmetic_image2D.jl")
    import .image2D_arithmetic: bundle_image2DBinary_arithmetic_factory, bundle_image2DIntensity_arithmetic_factory
    export bundle_image2DBinary_arithmetic_factory, bundle_image2DIntensity_arithmetic_factory
    include("libraries/image2D/barithmetic_image2D.jl")
    import .image2D_barithmetic: bundle_image2DIntensity_barithmetic_factory
    export bundle_image2DIntensity_barithmetic_factory

    #2D IMAGES TRANSCENDENTAL
    include("libraries/image2D/transcendental_image2D.jl")
    import .image2D_transcendental: bundle_image2DIntensity_transcendental_factory
    export bundle_image2DIntensity_transcendental_factory

    # 2D IMAGES Filtering
    include("libraries/image2D/filtering_image2D.jl")
    import .image2D_filtering: bundle_image2DIntensity_filtering_factory, bundle_image2DBinary_filtering_factory
    export bundle_image2DIntensity_filtering_factory, bundle_image2DBinary_filtering_factory

    include("libraries/image2D/orientation_common.jl")
    include("libraries/image2D/orientation_image2D.jl")
    import .image2D_orientation: bundle_image2DIntensity_orientation_factory
    export bundle_image2DIntensity_orientation_factory

    include("libraries/image2D/saliency_fixation_image2D.jl")
    import .image2D_saliency_fixation: bundle_image2DIntensity_saliency_fixation_factory
    export bundle_image2DIntensity_saliency_fixation_factory

    include("libraries/image2D/foreground_extraction_discrete_image2D.jl")
    import .image2D_foreground_extraction_discrete:
        bundle_image2DBinary_foreground_extraction_factory
    export bundle_image2DBinary_foreground_extraction_factory

    include("libraries/image2D/foreground_extraction_continuous_image2D.jl")
    import .image2D_foreground_extraction_continuous:
        bundle_image2DIntensity_foreground_extraction_factory
    export bundle_image2DIntensity_foreground_extraction_factory

    include("libraries/image2D/blob_extraction_image2D.jl")
    import .image2D_blob_extraction:
        bundle_image2DBinary_blob_extraction_factory,
        bundle_image2DIntensity_blob_extraction_factory
    export bundle_image2DBinary_blob_extraction_factory,
        bundle_image2DIntensity_blob_extraction_factory

    include("libraries/image2D/zoom_image2D.jl")
    import .image2D_zoom:
        bundle_image2DIntensity_zoom_factory,
        bundle_image2DBinary_zoom_factory,
        bundle_image2DSegment_zoom_factory
    export bundle_image2DIntensity_zoom_factory,
        bundle_image2DBinary_zoom_factory,
        bundle_image2DSegment_zoom_factory

    include("libraries/image2D/mask_shape_image2D.jl")
    import .image2D_mask_shape:
        bundle_image2DBinary_maskshape_factory,
        bundle_image2DIntensity_maskshape_factory
    export bundle_image2DBinary_maskshape_factory,
        bundle_image2DIntensity_maskshape_factory

    include("libraries/image2D/transform_image2D.jl")
    import .image2D_transform:
        bundle_image2DIntensity_transform_factory,
        bundle_image2DBinary_transform_factory,
        bundle_image2DSegment_transform_factory
    export bundle_image2DIntensity_transform_factory,
        bundle_image2DBinary_transform_factory,
        bundle_image2DSegment_transform_factory

    # VOLUMES (3D grayscale)
    include("libraries/image3D/volume_common.jl")
    include("libraries/image3D/volume_image3D.jl")
    include("libraries/image3D/volume_basic_image3D.jl")
    import .image3D_volume_basic:
        bundle_image3DIntensity_volume_basic_factory,
        bundle_image3DBinary_volume_basic_factory
    export bundle_image3DIntensity_volume_basic_factory,
        bundle_image3DBinary_volume_basic_factory
    import .image3D_volume:
        bundle_image3DIntensity_volume_factory,
        bundle_image3DBinary_volume_factory
    export bundle_image3DIntensity_volume_factory,
        bundle_image3DBinary_volume_factory
    include("libraries/image3D/volume_to_image2D.jl")
    import .image3D_to_image2D:
        bundle_image2DIntensity_fromVolume_factory,
        bundle_image2DBinary_fromVolume_factory
    export bundle_image2DIntensity_fromVolume_factory,
        bundle_image2DBinary_fromVolume_factory
    include("libraries/number/volume_from_img.jl")
    import .number_volumeFromImg:
        bundle_number_volumeShapeFromImg,
        bundle_number_volumeGranulometryFromImg,
        bundle_number_volumeProfileFromImg
    export bundle_number_volumeShapeFromImg,
        bundle_number_volumeGranulometryFromImg,
        bundle_number_volumeProfileFromImg

    # 2D IMAGES Segmentation
    include("libraries/image2D/segmentation_image2D.jl")
    import .image2D_segmentation: bundle_image2DSegment_segmentation_factory
    export bundle_image2DSegment_segmentation_factory

    include("libraries/float/orientation_summary.jl")
    import .float_orientation: bundle_float_orientation
    export bundle_float_orientation

    # 2D IMAGES MASK
    include("libraries/image2D/mask_image2D.jl")
    # import .experimental_image2D_mask: experimental_bundle_image2D_mask_factory
    # export experimental_bundle_image2D_mask_factory
    # import .experimental_image2D_mask: experimental_bundle_image2D_maskregion_factory
    # export experimental_bundle_image2D_maskregion_factory
    # import .experimental_image2D_mask: experimental_bundle_image2D_maskregion_relative_factory
    # export experimental_bundle_image2D_maskregion_relative_factory

    # DEFAULT CALLBAKCS
    include("fitters/default_callbacks.jl")
    export default_population_callback
    export default_mutation_callback
    export default_numbered_mutation_callback
    export default_free_numbered_mutation_callback
    export correct_all_nodes_callback
    export default_numbered_new_material_mutation_callback

    export default_ouptut_mutation_callback
    export default_decoding_callback
    export default_elite_selection_callback
    export default_eliteDistribution_selection_callback
    export default_early_stop_callback
    export default_free_mutation_callback
    export default_free_decoding_callback
    export eval_budget_early_stop, _make_ga_early_stop_callbacks_calls

    include("fitters/ga_callbacks.jl")
    export GA_POP_ARGS, GA_MUTATION_ARGS, GA_SELECTION_ARGS
    export ga_population_callback,
        ga_numbered_new_material_mutation_callback,
        ga_output_mutation_callback,
        ga_elite_selection_callback

    # ENDPOINTS
    include("endpoints/endpoint_structs.jl")
    export get_endpoint_results
    include("endpoints/psb2_metrics.jl")
    export EndpointBatchLevensthein
    export EndpointBatchAbsDifference
    export EndpointBatchVecDiff
    include("metrics_trackers/aim_callback.jl")
    export AIM_LossEpoch
    # FIT
    include("fitters/fit_utils.jl")
    include("fitters/callbacks_callers.jl")
    include("fitters/fit.jl")
    include("fitters/ga_fit.jl")
    include("fitters/fit_mt.jl")
    export fit
    export fit_mt
    export fit_ga, fit_ga_mt

    # GRAPHMAGE
    include("graphmage/graphmage.jl")
    export GraphMAGENode, GraphMAGEConfig, GraphMAGEArchive, GraphMAGERunContext
    export run_graphmage, expand_node!, select_node, backpropagate!
    export ucb_score, annealed_c, forced_exploration_score
    export used_function_names, used_function_names_genotype, merge_used_function_names, subset_metalibrary, remap_genome_to_library!
    export build_behavior_probes, compute_behaviors_for_population, compute_behaviors_independently
    export evaluate_archive_outputs_on_samples, set_val_fitness!
    export save_graphmage_archive, load_graphmage_archive
    export merge_graphmage_archives
    export plot_graphmage_archive
    export new_graphmage_graph, add_node!, get_node, all_node_labels, add_edge_checked!
    export best_train_node_label

    # Ski region properties
    include("libraries/ski/types.jl")
    include("libraries/ski/kernels.jl")
    using .ski: bundle_ski_basic, bundle_ski_properties, bundle_ski_vector,
        bundle_float_ski, bundle_image2DBinary_ski_factory,
        bundle_image2DIntensity_ski_factory
    export SkiRegions, SkiVector, bundle_ski_basic, bundle_ski_properties, bundle_ski_vector,
        bundle_float_ski, bundle_image2DBinary_ski_factory,
        bundle_image2DIntensity_ski_factory
    export get_ski_bundles, get_extension_ski_binaryimg, get_extension_ski_intensityimg, get_extension_ski_float

    # PRE MADE BUNDLES
    include("libraries/pre_made_libraries.jl")
    export get_extension_nb, get_image_scalar_bundles
    export get_extension_intensityimg
    export get_extension_binaryimg
    export get_extension_saliency_intensityimg
    export get_extension_foreground_intensityimg
    export get_extension_foreground_binaryimg
    export get_extension_blob_intensityimg
    export get_extension_blob_binaryimg
    export get_extension_locate_nb
    export get_extension_zoom_intensityimg
    export get_extension_zoom_binaryimg
    export get_extension_zoom_segmentimg
    export get_extension_decision_nb
    export get_extension_similarity_nb
    export get_extension_descriptors_nb
    export get_extension_volume_intensityimg
    export get_extension_volume_binaryimg
    export get_extension_volume_to_intensityimg
    export get_extension_volume_to_binaryimg
    export get_extension_volume_nb
    export get_extension_maskshape_binaryimg
    export get_extension_maskshape_intensityimg
    export get_extension_transform_intensityimg
    export get_extension_transform_binaryimg
    export get_extension_transform_segmentimg
    export get_extension_color_statistics_rgb_intensityimg
    export get_extension_rgbimg
    export get_extension_spatial_rgbimg
    export get_extension_rgb_compositionimg
    export get_extension_segmentimg

    # FILE TRACKING
    include("metrics_trackers/local_file.jl")

    # SN TRACKING --- ---
    include("search_network/sn_types.jl")
    # --  fns to extract info
    include("search_network/hashers.jl")
    include("search_network/edge_prop_getters.jl")
    include("search_network/node_hashers.jl")

    # -- sn writer
    include("search_network/sn_writer_init_utils.jl")
    include("search_network/utils.jl")
    include("search_network/sn_callbacks.jl")


    # Test utils
    include("test_utils.jl")

    # MAP ELITES
    include("population/mapelites_repertoire.jl")
    include("fitters/mapelites_callbacks.jl")
    include("fitters/me_fit.jl")

    # NSGA2
    include("fitters/nsga2_callbacks.jl")
    include("fitters/nsga2_fit.jl")

    include("fitters/stn_callbacks.jl")
    include("fitters/stn_fit.jl")

    # CROSSOVER
    include("crossover/mage_crossover.jl")

    # MODULAR
    include("libraries/modular_function.jl")
    include("libraries/modular_library.jl")
    include("libraries/llm_generated_functions.jl")
    include("libraries/subgraph_selection.jl")
    export GeneratedFunctionSpec, GeneratedFunctionValidationReport
    export GeneratedFunctionArtifact, GeneratedFunctionAttempt
    export GeneratedFunctionSynthesisResult, SourceBackedFunction
    export AbstractGeneratedFunctionClient
    export LlamaCppGeneratedFunctionClient,
        GeminiGeneratedFunctionClient,
        OpenAICompatibleGeneratedFunctionClient
    export make_llm_generated_function_client
    export generated_function_bindings, render_generated_function_source
    export compile_generated_function, validate_generated_function
    export generated_function_library_index, install_generated_function!
    export render_generated_function_context, synthesize_validated_function
    export generate_function_spec, repair_function_spec

    # AUTOMATICALLY DEFINED FUNCTIONS
    include("adf/types.jl")
    include("adf/library_extension.jl")
    include("adf/usage.jl")
    include("adf/genome_flatten.jl")
    include("adf/serialization.jl")
    include("adf/extract.jl")
    include("adf/native_frames.jl")
    export adf_genome_from_step, adf_step_input_indices
    export evaluate_population_steps_into!, sequential_step_values
    export set_node_input_connection!, set_output_node_connection!
    export ADFRegistry, ADFSlotFunction, EmptyADFDefinition, ActiveADFDefinition
    export SavedADFRef, SavedADFDefinition, SavedADFEnvironment
    export SavedIndividualWithADFEnvironment
    export extend_fn_lib_adf!, replace_adf_slot!, adf_is_empty
    export direct_adf_usage, recursive_adf_dependencies, can_replace_adf_slot
    export flatten_adfs
    export adf_source, adf_sources
    export saved_adf_ref, saved_adf_definition, saved_adf_environment
    export saved_individual_with_adfs, saved_adf_dependency_order
    export save_adf_environment, load_adf_environment
    export save_individual_with_adfs, load_individual_with_adfs

    # EXT
    #include("libraries/float/MAGE_RADIOMICS.jl")
    #function _FOS_MeanFeatureValue()
    #    @error "MAGE_RADIOMICS_EXT must be loaded to use"
    #end
    #export _FOS_MeanFeatureValue

    export ConstantNode

    # EXT PYCMA
    include("ext.jl")
    include("dso/TypedGraphBridge.jl")
    export make_cma_nodes!, get_cma_nodes, mutate_cma!
end
