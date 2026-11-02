```@meta
CurrentModule = MAGE
```

# Image-to-scalar inputs and inference

Choose operators by their spatial meaning as well as their return type. A
volume is not a stack of unrelated 2D images, and a colour channel is not a
spatial coordinate.

## Which bundles belong in a library

| Family | Inputs | Meaning |
|:--|:--|:--|
| `bundle_number_reduceFromImg` | Any dimension; accepted pixel kinds vary by operator | Stored sample count, axis sizes, histogram and whole-array statistics |
| `bundle_number_intensityStatsFromImg` | Intensity arrays: 2D, RGB or volumes | All 51 intensity statistics, including inside/outside/difference forms |
| `bundle_number_similarityNDFromImg` | Intensity or binary arrays of equal size | MSE, MAE, correlation, histograms and foreground overlap |
| `bundle_number_similarity2DFromImg` | 2D intensity or binary | Block SSIM, chamfer distance and x/y profile shifts |
| Coordinate bundles | 2D or 3D intensity/binary | Row/column of the maximal sample (maximum channel for RGB) |
| Region and Haar bundles | 2D; pixel kinds vary | Planar windows and their locations |
| Orientation and GLCM | 2D intensity; GLCM also accepts labels | Planar gradients and directional co-occurrences |
| Image graph | 2D binary | Graph from planar component centroids and Delaunay triangles |
| Locate, object, shape and granulometry bundles | 2D intensity or binary | Planar components, Hu moments, morphology and geometry |
| Template matching | 2D intensity or binary | A planar window searched in another image |
| Volume shape, granulometry and profile bundles | 3D intensity or binary; profiles require intensity | Voxel geometry, volumetric morphology and spatial depth |

The original `bundle_number_similarityFromImg` remains a compatibility
collection containing all 13 operators. Use the separate ND and 2D bundles
when assembling a new library. No operator has been deleted or renamed.

```@docs
bundle_number_similarityNDFromImg
bundle_number_similarity2DFromImg
```

[`get_image_scalar_bundles`](@ref) filters individual operators using their methods,
the available concrete input types and the maximum node arity. For example:

```julia
I = typeof(image)
B = typeof(mask)
bundles = get_image_scalar_bundles([I, B, Float64]; domain=:rgb, max_arity=3)
```

Append these extension bundles to a scalar library whose basic bundle already
provides identity and constant operators. This supplies shared statistics and
comparisons, without planar or volumetric geometry. Pass `domain=:volume` for volumetric descriptors, or `:image2D` for
planar features. Existing `get_extension_*_nb()` collections retain their
membership and order for compatibility with saved configurations.

RGB is stored as `H×W×3` intensity samples. A volume of depth three has exactly
the same Julia type. Dispatch cannot distinguish their intended meaning;
the domain argument prevents the selector from treating colour as depth.
Directly adding a volume bundle to an RGB configuration still gives volume
semantics, so choose the appropriate bundle collection.

## ROI selection

Intensity statistics accept:

- A binary or intensity ROI with exactly the source's size parameter `S`.
  Intensity membership is `value ≥ 0.5`.
- For a 3D source, a 2D ROI with the same height and width. It is repeated
  logically over every channel/depth slice without allocating a replicated
  mask. Each selected channel sample or voxel contributes independently.

A full `H×W×3` ROI selects individual channel samples; it is not converted to
a 2D colour mask. A 3D ROI cannot select a 2D source. Masked MSE, MAE and
correlation similarly accept full-size binary masks and spatial 2D masks.

MAGE's framework requires a trailing `args...` on operators. Thus `hasmethod`
can find a unary whole-image method when an invalid second image is supplied.
Such an image is rejected rather than silently ignored as a whole-image call.
Required ROI methods (`stat_x_out`, `stat_x_diff`) share their size parameters
in dispatch. Other unused trailing framework arguments remain supported.

## Channel pooling is not luminance

A mean of an RGB array averages all red, green and blue samples. Histogram,
entropy, quantile and overlap operators use the same sample-wise convention.
Use an RGB-to-intensity operator first when the intended statistic concerns
luminance or another colour feature.

```@setup scalar_contract
using MAGE, Markdown
include(joinpath(dirname(pathof(MAGE)), "..", "docs", "gallery_helpers.jl"))
S = MAGE.number_intensityStatsFromImg
# Left column red, right column blue. Each pixel has channel mean 1/3.
channels = zeros(2, 2, 3)
channels[:, 1, 1] .= 1
channels[:, 2, 3] .= 1
rgb = g_name!(g_intensity(channels), "red/blue RGB")
roi = g_name!(g_binary([true false; true false]), "left-column spatial ROI")
mean_all = g_call(S.stat_mean, rgb)
mean_inside = g_call(S.stat_mean, rgb, roi)
mean_outside = g_call(S.stat_mean_out, rgb, roi)
mean_difference = g_call(S.stat_mean_diff, rgb, roi)
@assert mean_all ≈ 1/3 && mean_inside ≈ 1/3 && mean_outside ≈ 1/3
@assert mean_difference == 0.0
assets = g_assets("scalar_contract")
canvas = [RGB(Float64(rgb.img[r,c,1]), Float64(rgb.img[r,c,2]), Float64(rgb.img[r,c,3])) for r in 1:2,c in 1:2]
g_save(assets, "rgb.png", g_up(canvas, 48))
g_save(assets, "roi.png", g_up(g_canvas(roi), 48))
```

```@example scalar_contract
prefix = g_asset_prefix(library_page=false) # hide
Markdown.parse("| RGB input | 2D ROI (white selects) |\n|:--:|:--:|\n| ![RGB input]($prefix/scalar_contract/rgb.png) | ![spatial ROI]($prefix/scalar_contract/roi.png) |") # hide
```

```@example scalar_contract
(mean=mean_all, inside=mean_inside, outside=mean_outside, difference=mean_difference)
```

The differently coloured regions have equal pooled intensity. This is an
actual call to the registered statistics, not an approximation of a colour
conversion.

## Inference checks

Tests use `@inferred` on the registered functions themselves, before any
library caster runs. They exercise each scalar family and all intensity
statistics with `N0f8`, `N0f16`, `Float32` and `Float64` storage, full-size and
spatial ROIs, and RGB/volume inputs. Factory regressions also check that image
constructors preserve the specialised size and pixel type.

GLCM quantisation bounds every bin explicitly: fixed-point rounding must not
produce `bins + 1`. All-zero inputs occupy the first level. The raw symmetric
co-occurrence counts are retained; this does not introduce probability
normalisation. Non-finite distance/size parameters use their defaults.

The volume principal-axis calculation uses an explicit covariance loop to
avoid capturing a changing count in a boxed comprehension. This preserves
its voxel-width correction and eigenvalue calculation while allowing the
elongation, flatness and centroid operators to infer their scalar results.

## Measured calls

```@example scalar_contract
# Rendering and fixture construction are excluded; see Timing methodology.
g_timings()
```

## Same-size binary ROI overloads

The scalar reduction and location overloads below take an `SImageND` binary
mask with exactly the source size type `S`. A mask selects samples; excluded
samples are never replaced by zeros. For a volume the ROI is a full 3D mask;
for RGB it selects individual channel samples. Existing statistics retain their
previous additional ROI forms for compatibility.

```julia
img = SImageND(IntensityPixel{Float64}.([0.1 0.8; 0.3 0.9]))
roi = SImageND(BinaryPixel.([false true; false true]))
MAGE.number_reduceFromImg.reduce_sum(img, roi)  # 1.7
MAGE.number_reduceFromImg.reduce_mean(img, roi) # 0.85
```

| Family | ROI methods | Inputs |
|:--|:--|:--|
| Intensity reductions | `reduce_sum`, `reduce_mean`, `reduce_median`, `reduce_std`, `reduce_minimum`, `reduce_maximum` | `(img, roi)` |
| Counts and histograms | `reduce_length`, `reduce_nColors`, `reduce_histMode`, `reduce_histModeCount` | `(img, roi)` |
| Binary proportions | `reduce_propWhite`, `reduce_propBlack` | `(binary_img, roi)` |
| Foreground comparison | `sim_iou`, `sim_dice`, `sim_coverage`, `sim_hamming` | `(a, b, roi)`; foreground threshold 0.5 |
| Histogram comparison | `sim_hist_intersection`, `sim_hist_bhattacharyya` | `(a, b, roi)`; same-size inputs |
| Basic location | `com_x/y`, `spread_x/y`, `median_x/y`, `projpeak_x/y`, `first_x/y`, `last_x/y` | `(img, roi[, threshold])` |
| Distribution location | `contrast_x/y`, `odd_x/y`, `rare_x/y` | `(img, roi)`; `rare_*` also accepts `(img, roi, fraction)` |
| Motion location | `motion_x/y` | `(a, b, roi)`; includes every nonzero selected difference |
| Intensity extrema location | `argmax_x/y`, `argmin_x/y` | `(img, roi)` |

These location overloads also accept 3D sources: x and y summarize all selected
depth slices, retaining coordinates in the original image. Ties for extrema
use the first sample in column-major order. Histogram-mode ties select the
smallest value. Standard deviation uses the sample convention (`n - 1`), with
zero for a singleton selection.

Empty selections return zero for reductions, histogram comparisons, Hamming
and spread; location operators return 0.5. IoU, Dice and coverage return 1
for an empty ROI, matching their empty-foreground conventions.

Streaming reductions, overlap comparisons and moment locations use scalar
accumulators. Median, histogram and projection operators reuse task-local
scratch; first calls or increased capacity may allocate. `N0f8` median, mode
and distinct-value counts use an exact 256-bin histogram, avoiding dictionary
probes and selected-value buffers. No image-sized masked
copy is constructed. Runtime performance must be measured on an idle machine;
no timing claims follow solely from this implementation.

Measured results and the reproducible CPU-1 command are recorded in
`validation/binary_roi_results.md`.

All new signatures consume at most three MAGE inputs. No node arity change is
required. Existing `stat_*` intensity statistics and `sim_mse`, `sim_mae`,
`sim_correlation` already provide ROI overloads.

### Distribution and motion location details

`contrast_*`, `odd_*` and `rare_*` compute their reference distribution from
selected samples only. Contrast uses the selected mean; odd uses the most
populated of 256 bins (lowest bin on ties), with the same bin-center weighting
as the whole-image method. Rare uses `fraction * selected_count` as the maximum
bin count, including equality. The default fraction is 0.05; explicit fractions
use the existing clamp/default rules.

An all-black binary ROI selects nothing: all eight location functions return
`0.5`, without division by zero. An all-white ROI selects the whole source and
matches the existing 2D whole-image methods (within floating-point rounding).
For 3D sources, coordinates pool selected voxels over depth. Uniform selected
values have zero contrast and zero off-mode mass, so contrast and odd return
`0.5`. Rare also returns `0.5` when no selected value qualifies as rare. At
fraction 1, every selected sample qualifies, including a constant selection;
the result is the ROI's geometric centroid. Identical frames have zero motion
and return `0.5` for every ROI.

Motion accepts `(a, b, roi)` with no adjustable threshold, keeping arity at
three. A change outside ROI contributes no mass. Thresholded ROI motion would
require a fourth input or a separately named fixed-threshold variant.

The location kernels make one pass for motion and two for distribution
locations, using scalar moments and at most a reusable 256-bin histogram.
They construct neither a masked image nor coordinate/index arrays. Validation
and CPU-1 measurements are recorded in `validation/roi_locate_results.md`.

### Further ROI candidates

| Family | Possible semantics | Arity decision |
|:--|:--|:--|
| `region_*`, Haar | Intersect the existing window with ROI; retain original window geometry | `(img, roi, position)` variant with fixed region size or diagonal position; full coordinates/size require 4+ inputs |
| Window refinement / peak | Intersect ROI with the existing local window | `(img, roi, s)` with x=y=s; independent x/y needs 4 |
| Orientation summaries | Compute responses on the original image, aggregate inside ROI | 2; define neighbourhood handling before implementation |
| Shape and topology | Describe clipped foreground; ROI cuts may split objects or introduce boundaries | 2; audit existing descriptor ROI semantics first |
| Object statistics | Select whole objects by overlap or clip objects before measuring | 2–3; explicitly distinguish these policies |
| Granulometry | Morph original image then measure inside ROI, or constrain morphology to ROI | 2–3; boundary policy changes results |
| GLCM | Count pairs only when both endpoints are selected; normalize selected pair counts | `(img, roi, distance)` with fixed quantization; distance + levels needs 4 |
| SSIM | Aggregate valid blocks, or compute masked block moments with minimum occupancy | 3; block validity needs a documented rule |
| Chamfer / graphs | Restrict points to ROI, then recompute distances / graph structure | 3 or fewer; substantial workspace remains necessary |
| Template matching / shifts | Define whether ROI restricts template, target search or scored overlap | Separate named variants; full parameterization may need 4+ |
| Histograms of differently sized images | One ROI per image | 4, or a bundled pair type |
| Image-producing operators | Define outside-ROI output and whether neighbourhoods can read outside ROI | Usually 2–3; output allocation remains separate from ROI overhead |

Scalar-only, string, list and search/genome operations do not have spatial ROI
semantics. Existing mask-generation and masking operators already express
selection directly.
