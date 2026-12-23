//! Tests for built-in mathematical functions, mostly corresponding to `naga::MathFunction`.
//!
//! Note: Packing/unpacking functions are located in [`super::pack_and_unpack`].

use std::f32::consts as f32c;

use naga_rust_embed::rt::{Scalar, Vec2, Vec3, Vec4};
use naga_rust_embed::wgsl;

// TODO: This test suite should include a test for every variant of `naga::MathFunction`,
// ideally checked for exhaustiveness, but that will be tricky.

// -------------------------------------------------------------------------------------------------

macro_rules! math_function_test {
    // Ideally we would build shim code, but we can't pass `concat!()` to `wgsl!()`.
    (
        $test_name:ident,
        $code:literal,
        epsilon = $epsilon:literal,
        [$( ($case_args:tt, $case_result:expr) ),* $(,)?]
    ) => {
        #[test]
        fn $test_name() {
            wgsl!($code);
            $( {
                let expected = $case_result;
                let actual = shim $case_args;
                assert!(
                    ApproxEq::approx_eq(actual, expected, $epsilon),
                    "case {case} expected to produce {expected:?}, but produced {actual:?}",
                    case = stringify!($case_args)
                );
            } )*
        }
    };
}

/// Approximate comparison for vectors etc.
trait ApproxEq<Rhs = Self> {
    type Elem: Copy;
    fn approx_eq(self, other: Rhs, epsilon: Self::Elem) -> bool;
}
impl ApproxEq for i32 {
    type Elem = i32;
    fn approx_eq(self, other: Self, epsilon: Self::Elem) -> bool {
        (self - other).abs() <= epsilon
    }
}
impl ApproxEq for f32 {
    type Elem = f32;
    fn approx_eq(self, other: Self, epsilon: Self::Elem) -> bool {
        (self - other).abs() <= epsilon
    }
}
impl ApproxEq for Scalar<f32> {
    type Elem = f32;
    fn approx_eq(self, other: Self, epsilon: Self::Elem) -> bool {
        self.0.approx_eq(other.0, epsilon)
    }
}
impl ApproxEq<f32> for Scalar<f32> {
    type Elem = f32;
    fn approx_eq(self, other: f32, epsilon: Self::Elem) -> bool {
        self.0.approx_eq(other, epsilon)
    }
}
impl ApproxEq for Vec2<f32> {
    type Elem = f32;
    fn approx_eq(self, other: Self, epsilon: Self::Elem) -> bool {
        self.x().approx_eq(other.x(), epsilon) && self.y().approx_eq(other.y(), epsilon)
    }
}
impl ApproxEq for Vec3<f32> {
    type Elem = f32;
    fn approx_eq(self, other: Self, epsilon: Self::Elem) -> bool {
        self.x().approx_eq(other.x(), epsilon)
            && self.y().approx_eq(other.y(), epsilon)
            && self.z().approx_eq(other.z(), epsilon)
    }
}
impl ApproxEq for Vec4<f32> {
    type Elem = f32;
    fn approx_eq(self, other: Self, epsilon: Self::Elem) -> bool {
        self.x().approx_eq(other.x(), epsilon)
            && self.y().approx_eq(other.y(), epsilon)
            && self.z().approx_eq(other.z(), epsilon)
            && self.w().approx_eq(other.w(), epsilon)
    }
}

// -------------------------------------------------------------------------------------------------

math_function_test!(
    abs,
    "fn shim(x: f32) -> f32 { return abs(x); }",
    epsilon = 0.,
    [((-1.0,), 1.0), ((0.0,), 0.0), ((1.0,), 1.0)]
);

// TODO: a* trig functions

math_function_test!(
    clamp_float,
    "fn shim(x: f32, min: f32, max: f32) -> f32 { return clamp(x, min, max); }",
    epsilon = 0.,
    [
        ((0.0, 1.0, 2.0), 1.0),
        ((1.0, 1.0, 2.0), 1.0),
        ((2.0, 1.0, 2.0), 2.0),
        ((3.0, 1.0, 2.0), 2.0),
        ((0.0, 2.0, 1.0), 1.0),
        ((1.0, 2.0, 1.0), 1.0),
        ((2.0, 2.0, 1.0), 1.0),
        ((3.0, 2.0, 1.0), 1.0),
    ]
);

math_function_test!(
    ceil,
    "fn shim(x: f32) -> f32 { return ceil(x); }",
    epsilon = 0.,
    [
        ((1.5,), 2.0),
        ((1.0,), 1.0),
        ((0.5,), 1.0),
        ((0.0,), 0.0),
        ((-0.5,), 0.0),
        ((-1.0,), -1.0),
        ((-1.5,), -1.0)
    ]
);

math_function_test!(
    clamp_integer,
    "fn shim(x: i32, min: i32, max: i32) -> i32 { return clamp(x, min, max); }",
    epsilon = 0,
    [
        ((0, 1, 2), 1),
        ((1, 1, 2), 1),
        ((2, 1, 2), 2),
        ((3, 1, 2), 2),
        ((0, 2, 1), 1),
        ((1, 2, 1), 1),
        ((2, 2, 1), 1),
        ((3, 2, 1), 1),
    ]
);

math_function_test!(
    cos,
    "fn shim(x: f32) -> f32 { return cos(x); }",
    epsilon = 1e-6,
    [
        ((0.0,), 1.0),
        ((f32c::FRAC_PI_2,), 0.0),
        ((f32c::PI,), -1.0),
    ]
);

// TODO: cosh
// TODO: count*

math_function_test!(
    cross,
    "fn shim(a: vec3f, b: vec3f) -> vec3f { return cross(a, b); }",
    epsilon = 0.,
    [
        (
            (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0)),
            Vec3::new(0.0, 0.0, 1.0)
        ),
        (
            (Vec3::new(0.0, 1.0, 0.0), Vec3::new(1.0, 0.0, 0.0)),
            Vec3::new(0.0, 0.0, -1.0)
        ),
        (
            (Vec3::new(1.0, 2.0, 3.0), Vec3::new(4.0, 5.0, 6.0)),
            Vec3::new(-3.0, 6.0, -3.0)
        )
    ]
);

// TODO: degrees
// TODO: determinant

math_function_test!(
    distance,
    "fn shim(p: vec3f, q: vec3f) -> f32 { return distance(p, q); }",
    epsilon = 1e-6,
    [(
        (Vec3::new(10.0, 20.0, 30.0), Vec3::new(11.0, 22.0, 33.0)),
        14.0_f32.sqrt()
    )]
);

// TODO: dot*
// TODO: exp
// TODO: extractBits
// TODO: faceForward
// TODO: first*
// TODO: floor
// TODO: fma
// TODO: fract
// TODO: frexp
// TODO: insertBits
// TODO: inverseSqrt
// TODO: ldexp
// TODO: length
// TODO: log, log2

math_function_test!(
    max_float,
    "fn shim(x: f32, y: f32) -> f32 { return max(x, y); }",
    epsilon = 0.,
    [((1.0, 2.0), 2.0), ((2.0, 1.0), 2.0), ((1.0, 1.0), 1.0)]
);

math_function_test!(
    max_integer,
    "fn shim(x: i32, y: i32) -> i32 { return max(x, y); }",
    epsilon = 0,
    [((1, 2), 2), ((2, 1), 2), ((1, 1), 1)]
);

math_function_test!(
    min_float,
    "fn shim(x: f32, y: f32) -> f32 { return min(x, y); }",
    epsilon = 0.,
    [((1.0, 2.0), 1.0), ((2.0, 1.0), 1.0), ((1.0, 1.0), 1.0)]
);

math_function_test!(
    min_integer,
    "fn shim(x: i32, y: i32) -> i32 { return min(x, y); }",
    epsilon = 0,
    [((1, 2), 1), ((2, 1), 1), ((1, 1), 1)]
);

math_function_test!(
    mix_scalar_scalar,
    "fn shim(x: f32, y: f32, a: f32) -> f32 { return mix(x, y, a); }",
    epsilon = 0.,
    [
        ((10.0, 20.0, 0.0), 10.0),
        ((10.0, 20.0, 0.5), 15.0),
        ((10.0, 20.0, 1.0), 20.0),
    ]
);

math_function_test!(
    mix_vector_scalar,
    "fn shim(x: vec3f, y: vec3f, a: f32) -> vec3f { return mix(x, y, a); }",
    epsilon = 0.,
    [
        (
            (
                Vec3::new(10.0, 10.0, 10.0),
                Vec3::new(20.0, 30.0, 40.0),
                0.0
            ),
            Vec3::new(10.0, 10.0, 10.0)
        ),
        (
            (
                Vec3::new(10.0, 10.0, 10.0),
                Vec3::new(20.0, 30.0, 40.0),
                0.5
            ),
            Vec3::new(15.0, 20.0, 25.0)
        ),
        (
            (
                Vec3::new(10.0, 10.0, 10.0),
                Vec3::new(20.0, 30.0, 40.0),
                1.0
            ),
            Vec3::new(20.0, 30.0, 40.0)
        ),
    ]
);

math_function_test!(
    mix_vector_vector,
    "fn shim(x: vec3f, y: vec3f, a: vec3f) -> vec3f { return mix(x, y, a); }",
    epsilon = 0.,
    [(
        (
            Vec3::new(10.0, 10.0, 10.0),
            Vec3::new(20.0, 30.0, 40.0),
            Vec3::new(0.0, 0.5, 1.0)
        ),
        Vec3::new(10.0, 20.0, 40.0)
    ),]
);

// TODO: modf
// TODO: normalize
// TODO: MathFunction::Outer (not documented, not WGSL)
// TODO: pow
// TODO: quantizeToF16
// TODO: radians
// TODO: reflect
// TODO: refract
// TODO: sign

math_function_test!(
    sin,
    "fn shim(x: f32) -> f32 { return sin(x); }",
    epsilon = 1e-6,
    [((0.0), 0.0), ((f32c::FRAC_PI_2), 1.0), ((f32c::PI), 0.0),]
);

// TODO: sinh

math_function_test!(
    smoothstep,
    "fn shim(x: f32, edge0: f32, edge1: f32) -> f32 { return smoothstep(x, edge0, edge1); }",
    epsilon = 0.,
    [
        ((0.0, 10.0, 20.0), 0.0),
        ((10.0, 10.0, 20.0), 0.0),
        ((15.0, 10.0, 20.0), 0.5),
        ((20.0, 10.0, 20.0), 1.0),
        ((30.0, 10.0, 20.0), 1.0),
    ]
);

// TODO: sqrt
// TODO: step
// TODO: tan
// TODO: tanh
// TODO: transpose
// TODO: trunc
