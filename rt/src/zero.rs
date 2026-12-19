/// The [WGSL zero value] of a type as a [constant expression].
///
/// For all scalar, vector, and matrix types, this is the same as the [`Default`] value.
///
/// [WGSL zero value]: https://www.w3.org/TR/2026/CRD-WGSL-20261128/#zero-value
/// [constant expression]: https://doc.rust-lang.org/reference/const_eval.html#r-const-eval.const-expr
pub trait Zero {
    const ZERO: Self;
}

/// Returns the [WGSL zero value] of a type.
///
/// For all scalar, vector, and matrix types, this is the same as the [`Default`] value,
/// but unlike [`Default::default()`], it can be used as a constant expression.
///
/// [WGSL zero value]: https://www.w3.org/TR/2026/CRD-WGSL-20261128/#zero-value
pub const fn zero<T: Zero>() -> T {
    T::ZERO
}

impl Zero for bool {
    const ZERO: Self = false;
}
impl Zero for i32 {
    const ZERO: Self = 0;
}
impl Zero for u32 {
    const ZERO: Self = 0;
}
// impl Zero for f16 -- f16 is unstable
impl Zero for f32 {
    const ZERO: Self = 0.0;
}

// Zero for Vec* is implemented in its module.
// Zero for Mat* is implemented in its module.

impl<T: Zero, const N: usize> Zero for [T; N] {
    const ZERO: Self = [T::ZERO; N];
}

// Zero for shader-defined structs is implemented by the translator.
