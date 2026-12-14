using MAGE
using Documenter

DocMeta.setdocmeta!(MAGE, :DocTestSetup, :(using MAGE); recursive = true)

makedocs(;
    root = @__DIR__,
    modules = [MAGE],
    authors = "Camilo De La Torre <camilo.de-la-torre@ut-capitole.fr> and contributors",
    repo = "https://github.com/camilodlt/MAGE.jl/blob/{commit}{path}#{line}",
    sitename = "MAGE.jl",
    # Every docstring in MAGE must appear somewhere in the manual. Do not lower
    # this to :none -- that is what let ~190 docstrings drift out of the docs.
    checkdocs = :exports,
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://camilodlt.github.io/MAGE.jl",
        repolink = "https://github.com/camilodlt/MAGE.jl",
        edit_link = "main",
        assets = String[],
        # The catalogue is one generated table per bundle; it outgrows the
        # default 200 KiB page limit by design. Every other page keeps it.
        size_threshold_ignore = ["libraries/catalogue.md"],
    ),
    pages = [
        "Home" => "index.md",
        "Getting Started" => "getting_started.md",
        "Examples" => ["sr_example.md"],
        "Manual" => [
            "Model Config" => "config.md",
            "Genome and Nodes" => "genome.md",
            "Libraries" => "libraries.md",
            "Programs" => "programs.md",
            "Population evaluation" => "evaluation.md",
            "Typed population evaluation" => "typed_population_engines.md",
            "Image output buffers" => "library_out_keyword.md",
            "Allocating image kernels" => "library_out_copy_inventory.md",
            "Mutations" => "mutations.md",
            "Crossover" => "crossover.md",
            "Fitters and Callbacks" => "fitters.md",
            "Endpoints and Tracking" => "endpoints.md",
            "Image Types" => "image_types.md",
            "Image-to-scalar inputs" => "image_scalar_contract.md",
            "Timing methodology" => "timings.md",
        ],
        "Advanced" => [
            "Automatically Defined Functions" => "adf.md",
            "GraphMAGE" => "graphmage.md",
            "Generated Functions" => "generated_functions.md",
            "Search Networks" => "search_networks.md",
            "Package Extensions" => "extensions.md",
        ],
        "Function Libraries" => [
            "Bundle Catalogue" => "libraries/catalogue.md",
            "Bool Lib" => "libraries/bool.md",
            "Element Lib" => "libraries/element.md",
            "String Lib" => "libraries/string.md",
            "Number Lib" => "libraries/number.md",
            "Float Lib" => "libraries/float.md",
            "Integer Lib" => "libraries/integer.md",
            "Image Lib" => "libraries/image.md",
            "Core Image Bundle Reference" => "libraries/image_bundles.md",
            "Core Image Operators" => "libraries/image_core.md",
            "RGB Images and Color Statistics" => "libraries/color_statistics_rgb.md",
            "Spatial RGB Features" => "libraries/spatial_rgb.md",
            "RGB Composition" => "libraries/composition_rgb.md",
            "Discrete Foreground Extraction Lib" => "libraries/foreground_extraction.md",
            "Continuous Foreground Extraction Lib" => "libraries/foreground_extraction_continuous.md",
            "Blob Extraction Lib" => "libraries/blob_extraction.md",
            "Object Attention: Locate and Zoom" => "libraries/object_attention.md",
            "Mask Shape Clean-up" => "libraries/mask_shape.md",
            "Geometric Transforms" => "libraries/transform.md",
            "Image Similarity and Template Matching" => "libraries/similarity.md",
            "Scalar Decisions and Motion" => "libraries/decision.md",
            "Descriptors for Image Classification" => "libraries/descriptors.md",
            "3D Volumes: CT, MRI and Microscopy" => "libraries/volumes.md",
            "3D Volumes: Projections and Descriptors" => "libraries/volumes_projections.md",
            "Vector Generic Lib" => "libraries/list_generic.md",
            "Ski Region Properties" => "libraries/ski.md",
            "Vector Number Lib" => "libraries/list_number.md",
            "Vector Integer Lib" => "libraries/list_integer.md",
            "Vector String Lib" => "libraries/list_string.md",
            "Vector Tuple{T,T} Lib" => "libraries/list_tuple.md",
        ],
        "API Index" => "api.md",
    ],
)

# Keep branch documentation separate from the main development manual.
# Pull-request builds retain Documenter's normal preview behaviour.
docs_branch = get(ENV, "GITHUB_REF_NAME", "main") == "adf" ? "adf" : "main"
deploydocs(;
    repo = "github.com/camilodlt/MAGE.jl.git",
    devbranch = docs_branch,
    devurl = docs_branch == "adf" ? "adf" : "dev",
)
