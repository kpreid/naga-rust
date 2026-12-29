//! Tests for built-in mathematical functions, mostly corresponding to `naga::MathFunction`.
//!
//! Note: Packing/unpacking functions are located in [`super::pack_and_unpack`].

use std::f32::consts as f32c;

use naga_rust_embed::rt::{Mat2x2, Mat3x3, Scalar, Vec2, Vec3, Vec4};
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
    type Elem = u32;
    fn approx_eq(self, other: Self, epsilon: Self::Elem) -> bool {
        self.abs_diff(other) <= epsilon
    }
}
impl ApproxEq for u32 {
    type Elem = u32;
    fn approx_eq(self, other: Self, epsilon: Self::Elem) -> bool {
        self.abs_diff(other) <= epsilon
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

// vector form not tested because it is trivially macro-generated componentwise
math_function_test!(
    count_leading_zeros_i,
    "fn shim(x: i32) -> i32 { return countLeadingZeros(x); }",
    epsilon = 0,
    [((1), 31), ((2), 30), ((1 << 30), 1), ((-1), 0), ((-10), 0)]
);
math_function_test!(
    count_leading_zeros_u,
    "fn shim(x: u32) -> u32 { return countLeadingZeros(x); }",
    epsilon = 0,
    [
        ((1), 31),
        ((2), 30),
        ((1 << 30), 1),
        ((1 << 31), 0),
        ((u32::MAX), 0)
    ]
);

// vector form not tested because it is trivially macro-generated componentwise
math_function_test!(
    count_one_bits_i,
    "fn shim(x: i32) -> i32 { return countOneBits(x); }",
    epsilon = 0,
    [
        ((0b1), 1),
        ((0b10), 1),
        ((0b11), 2),
        ((0b1000_0010_0100), 3),
        ((-1), 32),
        ((-2), 31),
    ]
);
math_function_test!(
    count_one_bits_u,
    "fn shim(x: u32) -> u32 { return countOneBits(x); }",
    epsilon = 0,
    [
        ((0b1), 1),
        ((0b10), 1),
        ((0b11), 2),
        ((0b1000_0010_0100), 3),
    ]
);

// vector form not tested because it is trivially macro-generated componentwise
math_function_test!(
    count_trailing_zeros_i,
    "fn shim(x: i32) -> i32 { return countTrailingZeros(x); }",
    epsilon = 0,
    [((1), 0), ((2), 1), ((1 << 30), 30), ((-1), 0), ((-2), 1)]
);
math_function_test!(
    count_trailing_zeros_u,
    "fn shim(x: u32) -> u32 { return countTrailingZeros(x); }",
    epsilon = 0,
    [
        ((1), 0),
        ((2), 1),
        ((1 << 30), 30),
        ((1 << 31), 31),
        ((u32::MAX), 0)
    ]
);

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

math_function_test!(
    degrees,
    "fn shim(x: f32) -> f32 { return degrees(x); }",
    epsilon = 0.,
    [
        ((0.), 0.),
        // TODO: additional test cases require an epsilon
    ]
);

math_function_test!(
    determinant_2x2,
    "fn shim(m: mat2x2f) -> f32 { return determinant(m); }",
    epsilon = 0.,
    [
        ((Mat2x2::ZERO), 0.),
        ((Mat2x2::new(Vec2::new(2., 0.), Vec2::new(0., 3.))), 6.),
        (
            (Mat2x2::new(Vec2::new(100., 2.), Vec2::new(3., 100.))),
            9994.
        )
    ]
);

math_function_test!(
    determinant_3x3,
    "fn shim(m: mat3x3f) -> f32 { return determinant(m); }",
    epsilon = 0.,
    [
        ((Mat3x3::ZERO), 0.),
        (
            (Mat3x3::new(
                Vec3::new(2., 0., 0.),
                Vec3::new(0., 3., 0.),
                Vec3::new(0., 0., 5.)
            )),
            30.
        ),
        (
            (Mat3x3::new(
                Vec3::new(100., 2., 0.),
                Vec3::new(3., 100., 0.),
                Vec3::new(0., 0., 1.)
            )),
            9994.
        ),
        (
            (Mat3x3::new(
                Vec3::new(1., 2., 3.),
                Vec3::new(4., 5., 6.),
                Vec3::new(7., 8., 10.)
            )),
            -3.
        ),
    ]
);

math_function_test!(
    distance,
    "fn shim(p: vec3f, q: vec3f) -> f32 { return distance(p, q); }",
    epsilon = 1e-6,
    [(
        (Vec3::new(10.0, 20.0, 30.0), Vec3::new(11.0, 22.0, 33.0)),
        14.0_f32.sqrt()
    )]
);

// TODO: dot*Packed

math_function_test!(
    exp,
    "fn shim(x: f32) -> f32 { return exp(x); }",
    epsilon = 1e-5,
    [((0.0), 1.0), ((1.0), 1.0f32.exp()), ((2.0), 2.0f32.exp()),]
);

math_function_test!(
    extract_bits_signed,
    "fn shim(e: i32, offset: u32, count: u32) -> i32 { return extractBits(e, offset, count); }",
    epsilon = 0,
    [
        // Spec: "The result is 0 if c is 0."
        ((0b0111_0000_1111_1111, 0, 0), 0),
        ((0b0111_0000_1111_1111, 1, 0), 0),
        ((-0b0111_0000_1111_1111, 0, 0), 0),
        ((-0b0111_0000_1111_1111, 1, 0), 0),
        // Other cases
        ((0b0001_0010_1011_0111, 0, 4), 0b0111),
        ((0b0001_0010_1011_0111, 4, 4), -0b101),
        ((0b0001_0010_1011_0111, 7, 1), -0b1),
        ((0b1001_0010_1011_0111_u32.cast_signed(), 0, 4), 0b0111),
        ((0b1001_0010_1011_0111_u32.cast_signed(), 4, 4), -0b0101),
    ]
);

math_function_test!(
    extract_bits_unsigned,
    "fn shim(e: u32, offset: u32, count: u32) -> u32 { return extractBits(e, offset, count); }",
    epsilon = 0,
    [
        ((0b0111_0000_1111_1111, 0, 0), 0),
        ((0b0111_0000_1111_1111, 1, 0), 0),
        ((0b0111_0000_1111_1111, 0, 0), 0),
        ((0b0111_0000_1111_1111, 1, 0), 0),
        ((0b0001_0010_1011_0111, 0, 4), 0b0111),
        ((0b0001_0010_1011_0111, 4, 4), 0b1011),
        ((0b0001_0010_1011_0111, 7, 1), 0b1),
    ]
);

const VX: Vec3<f32> = Vec3::new(1., 0., 0.);
const VY: Vec3<f32> = Vec3::new(0., 1., 0.);
const VZ: Vec3<f32> = Vec3::new(0., 0., 1.);
const VARB: Vec3<f32> = Vec3::new(1., 2., 3.);
math_function_test!(
    face_forward_3f,
    "fn shim(x: vec3f, v1: vec3f, v2: vec3f) -> vec3f { return faceForward(x, v1, v2); }",
    epsilon = 0.,
    [
        // positive dot product
        ((VARB, VX, VX + VY), -VARB),
        // zero dot product
        ((VARB, VX, VY), -VARB),
        ((VARB, VX, VZ), -VARB),
        ((VARB, VX, -VY), -VARB),
        ((VARB, VX, -VZ), -VARB),
        ((VARB, VX, -VX), VARB),
        // negative dot product
        ((VARB, VX, -VX + VY), VARB),
    ]
);

// TODO: first*

math_function_test!(
    floor,
    "fn shim(x: f32) -> f32 { return floor(x); }",
    epsilon = 0.,
    [((1.5), 1.0), ((-1.5), -2.0)]
);

math_function_test!(
    fma,
    "fn shim(x: f32, y: f32, z: f32) -> f32 { return fma(x, y, z); }",
    epsilon = 0.,
    [((2., 3., 4.), 10.)]
);

math_function_test!(
    fract,
    "fn shim(x: f32) -> f32 { return fract(x); }",
    epsilon = 0.,
    [
        ((-1.25), 0.75),
        ((-1.00), 0.00),
        ((-0.75), 0.25),
        ((-0.50), 0.50),
        ((-0.25), 0.75),
        ((-0.00), 0.00),
        ((0.00), 0.00),
        ((0.25), 0.25),
        ((0.50), 0.50),
        ((0.75), 0.75),
        ((1.00), 0.00),
        ((1.25), 0.25),
    ]
);

// TODO: frexp

math_function_test!(
    insert_bits,
    "fn shim(e: u32, newbits: u32, offset: u32, count: u32) -> u32 {
        return insertBits(e, newbits,  offset, count);
    }",
    epsilon = 0,
    [
        // Note: 0xA = 0b1010 and 0xC = 0b1100 used as test bytes because they exercise
        // overwriting and preserving bits.
        ((0xAAAA_AAAA, 0xCCCC_CCCC, 0, 0), 0xAAAA_AAAA), // no change
        ((0xAAAA_AAAA, 0x0000_CCCC, 8, 16), 0xAACC_CCAA),
        ((0x0000_4321, 0x0000_8765, 16, 16), 0x8765_4321),
    ]
);

math_function_test!(
    inverse_sqrt,
    "fn shim(x: f32) -> f32 { return inverseSqrt(x); }",
    epsilon = 0.,
    [((4.0), 0.5), ((16.0), 0.25)]
);

// TODO: ldexp

math_function_test!(
    length,
    "fn shim(x: vec3f) -> f32 { return length(x); }",
    epsilon = 0.,
    [
        ((Vec3::new(0., 0., 0.)), 0.),
        ((Vec3::new(1., 0., 0.)), 1.),
        ((Vec3::new(0., 2., 0.)), 2.),
        ((Vec3::new(0., 0., 3.)), 3.),
        ((Vec3::new(-1., 0., 0.)), 1.),
        ((Vec3::new(3., 4., 0.)), 5.),
    ]
);

math_function_test!(
    log,
    "fn shim(x: f32) -> f32 { return log(x); }",
    epsilon = 1e-6,
    [((1.0), 0.0), ((2.0), 2.0f32.ln()), ((3.0), 3.0f32.ln()),]
);

math_function_test!(
    log2,
    "fn shim(x: f32) -> f32 { return log2(x); }",
    epsilon = 1e-6,
    [((1.0), 0.0), ((2.0), 1.0), ((4.0), 2.0)]
);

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

math_function_test!(
    normalize,
    "fn shim(x: vec3f) -> vec3f { return normalize(x); }",
    epsilon = 0.,
    [
        ((Vec3::new(1., 0., 0.)), Vec3::new(1., 0., 0.)),
        ((Vec3::new(0., 2., 0.)), Vec3::new(0., 1., 0.)),
        ((Vec3::new(0., 0., 3.)), Vec3::new(0., 0., 1.)),
        ((Vec3::new(-1., 0., 0.)), Vec3::new(-1., 0., 0.)),
    ]
);

// TODO: MathFunction::Outer (not documented, not WGSL)

math_function_test!(
    pow,
    "fn shim(a: f32, b: f32) -> f32 { return pow(a, b); }",
    epsilon = 1e-5, // Miri's randomization is indiscriminate
    [
        ((0., 1.), 0.),
        ((0., 2.), 0.),
        ((1., 0.), 1.),
        ((1., 1.), 1.),
        ((1., 2.), 1.),
        ((2., 0.), 1.),
        ((2., 1.), 2.),
        ((2., 2.), 4.),
    ]
);

// TODO: quantizeToF16

math_function_test!(
    radians,
    "fn shim(x: f32) -> f32 { return radians(x); }",
    epsilon = 1e-6,
    [
        ((0.), 0.),
        ((90.), f32c::FRAC_PI_2),
        ((180.), f32c::PI),
        ((270.), f32c::PI * 1.5),
    ]
);

// TODO: reflect
// TODO: refract

math_function_test!(
    reverse_bits_signed,
    "fn shim(x: i32) -> i32 { return reverseBits(x); }",
    epsilon = 0,
    [
        ((2), 0x4000_0000),
        ((0x4000_0000), 2),
        ((1), -0x8000_0000),
        ((-0x8000_0000), 1),
    ]
);
math_function_test!(
    reverse_bits_unsigned,
    "fn shim(x: u32) -> u32 { return reverseBits(x); }",
    epsilon = 0,
    [
        ((1), 0x8000_0000),
        ((0x8000_0000), 1),
        ((0xFF0F_0F00), 0x00F0_F0FF),
    ]
);

math_function_test!(
    sign,
    "fn shim(x: f32) -> f32 { return sign(x); }",
    epsilon = 0.,
    [
        ((-1.5), -1.),
        ((-1.0), -1.),
        ((-0.5), -1.),
        ((-0.), 0.), // we are allowed to not care about signed zero, and the == we do here doesn't care either
        ((0.), 0.),
        ((1.), 1.),
        ((100.), 1.),
    ]
);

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

math_function_test!(
    sqrt,
    "fn shim(x: f32) -> f32 { return sqrt(x); }",
    epsilon = 0.,
    [
        ((0.), 0.),
        ((1.), 1.),
        ((4.), 2.),
        ((9.), 3.),
        // TODO: additional test cases require an epsilon
    ]
);

math_function_test!(
    step,
    "fn shim(edge: f32, x: f32) -> f32 { return step(edge, x); }",
    epsilon = 0.,
    [
        ((-1., -2.), 0.),
        ((-1., -1.), 1.),
        ((-1., 0.), 1.),
        ((-0., -1.), 0.),
        ((-0., 0.), 1.),
        ((-0., 1.), 1.),
        ((0., -1.), 0.),
        ((0., 0.), 1.),
        ((0., 1.), 1.),
        ((1., 0.), 0.),
        ((1., 1.), 1.),
        ((1., 2.), 1.),
    ]
);

// TODO: tan, tanh (will need an epsilon)

// transpose() is tested in `matrices.rs`

math_function_test!(
    trunc,
    "fn shim(x: f32) -> f32 { return trunc(x); }",
    epsilon = 0.,
    [
        ((-2.0), -2.),
        ((-1.5), -1.),
        ((-1.0), -1.),
        ((-0.5), 0.),
        ((-0.0), 0.),
        ((0.0), 0.),
        ((0.5), 0.),
        ((1.0), 1.),
        ((1.5), 1.),
        ((2.0), 2.),
    ]
);
