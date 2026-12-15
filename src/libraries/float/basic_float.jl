"""
Basic `Float64` operators.

# Bundles

- [`bundle_float_basic`](@ref)

The exhaustive, always-current list of operators in each bundle is on the
[Bundle Catalogue](@ref) page.
"""
module float_basic

using DispatchDoctor
using ..MAGE: FunctionBundle, append_method!

# ################### #
# IDENTITY            #
# ################### #

fallback(args...) = return 0

"""
    bundle_float_basic

Float basics: `identity_float`, the constant `ret_1`, and the activations `tanh`
and `relu`.
"""
bundle_float_basic = FunctionBundle(fallback)

# FUNCTIONS ---

"""
    identity_float(from::Float64, args...)
"""
function identity_float(from::Float64, args...)
    return identity(from)
end

"""Return 1.0 without reading any inputs, including during scalar SR fallback."""
function ret_1(args...)
    return 1.0
end


function tanh_(x::T, args...) where {T <: Number}
    return tanh(x)
end

function relu_(x::T, args...) where {T <: Number}
    return ifelse(x > zero(T), x, zero(T))
end

append_method!(
    bundle_float_basic,
    identity_float;
    description = "Returns the input Float64 value unchanged.",
)
append_method!(
    bundle_float_basic,
    ret_1;
    description = "Returns the constant float value 1.0.",
)
append_method!(
    bundle_float_basic,
    tanh_,
    :tanh;
    description = "Applies hyperbolic tangent to a numeric input.",
)
append_method!(
    bundle_float_basic,
    relu_,
    :relu;
    description = "Applies ReLU by returning max(x, 0) for numeric inputs.",
)
end
