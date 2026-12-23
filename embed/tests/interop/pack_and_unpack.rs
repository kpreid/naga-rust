//! Tests for the `pack*` and `unpack*` family of functions.
//!
//! These get their own helper so that we can test their invertibility directly.

use naga_rust_embed::rt::{Vec2, Vec4};
use naga_rust_embed::wgsl;

// -------------------------------------------------------------------------------------------------

/// Generate test functions for a set of input/output pairs for packing and unpacking functions.
/// Specific features:
///
/// * Assertions print the packed values in hexadecimal.
/// * Pairs marked “reversible” are expected to unpack the same as they packed, and pairs marked
///   “irreversible” are only tested for packing, not unpacking.
///
/// There should be a reversible case with the same packed value as each irreversible case,
/// but this is not currently checked.
macro_rules! pack_unpack_test {
    // Ideally we would build shim code, but we can't pass `concat!()` to `wgsl!()`.
    // (TODO: But maybe the macro could meet us halfway by accepting multiple literals or tokens?)
    (
        $function_suffix:tt,
        $code:literal,
        reversible = [$( ($r_packed_expected:expr, $r_unpacked_expected:expr) ),* $(,)?],
        irreversible = [$( ($i_packed_expected:expr, $i_unpacked_expected:expr) ),* $(,)?],
    ) => {
        paste::paste! {
            #[allow(non_snake_case)]
            #[test]
            fn [< pack $function_suffix _reversible >]() {
                wgsl!($code);
                $({
                    let function_suffix = stringify!($function_suffix);
                    let packed_expected = $r_packed_expected;
                    let unpacked_expected = $r_unpacked_expected;
                    let packed_actual = pack(unpacked_expected);
                    assert!(
                        packed_actual == packed_expected,
                        "pack{function_suffix}({unpacked_expected:?}) should be {packed_expected:x}, but was {packed_actual:x}",
                    );

                    let roundtrip_unpacked_actual = unpack(packed_actual);
                    assert!(
                        roundtrip_unpacked_actual == unpacked_expected,
                        "unpack{function_suffix}({packed_actual:x}) should be {unpacked_expected:?}, but was {roundtrip_unpacked_actual:?}"
                    )
                })*
            }

            #[allow(non_snake_case)]
            #[test]
            fn [< pack $function_suffix _irreversible >]() {
                wgsl!($code);
                $({
                    let packed_expected = $i_packed_expected;
                    let unpacked_expected = $i_unpacked_expected;
                    let packed_actual = pack(unpacked_expected);
                    assert!(
                        packed_actual == packed_expected,
                        "pack{function_suffix}({unpacked_expected:?}) should be {packed_expected:x}, but was {packed_actual:x}",
                        function_suffix = stringify!($function_suffix),
                    );
                })*
            }
        }
    };
}

// -------------------------------------------------------------------------------------------------

pack_unpack_test!(
    4x8snorm,
    "fn pack(x: vec4f) -> u32 { return pack4x8snorm(x); }
    fn unpack(x: u32) -> vec4f { return unpack4x8snorm(x); }",
    reversible = [
        (
            0x03_02_01_00,
            Vec4::new(0., 1. / 127., 2. / 127., 3. / 127.)
        ),
        (
            0x7f_7e_7d_7c,
            Vec4::new(124. / 127., 125. / 127., 126. / 127., 127. / 127.)
        ),
        (
            0xFF_FE_FD_FC,
            Vec4::new(-4. / 127., -3. / 127., -2. / 127., -1. / 127.)
        ),
        (
            // companion to the irreversible case
            0x81_7f_7f_00,
            Vec4::new(0., 1., 1., -1.)
        ),
    ],
    irreversible = [(
        0x81_7f_7f_00,
        Vec4::new(0.25 / 127., 200. / 127., f32::INFINITY, -f32::INFINITY)
    ),],
);

pack_unpack_test!(
    4x8unorm,
    "fn pack(x: vec4f) -> u32 { return pack4x8unorm(x); }
    fn unpack(x: u32) -> vec4f { return unpack4x8unorm(x); }",
    reversible = [
        (
            0x03_02_01_00,
            Vec4::new(0., 1. / 255., 2. / 255., 3. / 255.)
        ),
        (
            0xFF_FE_FD_FC,
            Vec4::new(252. / 255., 253. / 255., 254. / 255., 255. / 255.)
        ),
        (
            // companion to the irreversible case
            0xFF_FF_00_00,
            Vec4::new(0., 0., 1., 1.)
        ),
    ],
    irreversible = [(
        0xFF_FF_00_00,
        Vec4::new(-1.0, 0.25 / 255., 1000. / 255., f32::INFINITY)
    ),],
);

pack_unpack_test!(
    4xI8,
    "fn pack(x: vec4i) -> u32 { return pack4xI8(x); }
    fn unpack(x: u32) -> vec4i { return unpack4xI8(x); }",
    reversible = [
        (0x03_02_01_00, Vec4::new(0, 1, 2, 3)),
        (0x81_80_7f_7e, Vec4::new(0x7e, 0x7f, -0x80, -0x7f)),
        (0xff_fe_fd_fc, Vec4::new(-4, -3, -2, -1)),
    ],
    irreversible = [
        // overflowing integers are masked to their lower 8 bits
        (0x00_00_fe_02, Vec4::new(0x1002, -0x1002, 0, 0)),
    ],
);

pack_unpack_test!(
    4xU8,
    "fn pack(x: vec4u) -> u32 { return pack4xU8(x); }
    fn unpack(x: u32) -> vec4u { return unpack4xU8(x); }",
    reversible = [
        (0x03_02_01_00, Vec4::new(0, 1, 2, 3)),
        (0xff_fe_fd_fc, Vec4::new(252, 253, 254, 255)),
    ],
    irreversible = [
        // overflowing integers are masked to their lower 8 bits
        (
            0x03_02_01_00,
            Vec4::new(0x100, 0x101, 0xff_ff02, 0xffff_ff03)
        ),
    ],
);

pack_unpack_test!(
    4xI8Clamp,
    "fn pack(x: vec4i) -> u32 { return pack4xI8Clamp(x); }
    fn unpack(x: u32) -> vec4i { return unpack4xI8(x); }",
    reversible = [
        (0x03_02_01_00, Vec4::new(0, 1, 2, 3)),
        (0x81_80_7f_7e, Vec4::new(0x7e, 0x7f, -0x80, -0x7f)),
        (0xff_fe_fd_fc, Vec4::new(-4, -3, -2, -1)),
    ],
    irreversible = [
        // overflowing integers are clamped
        (0x00_00_80_7f, Vec4::new(0x1002, -0x1002, 0, 0)),
    ],
);

pack_unpack_test!(
    4xU8Clamp,
    "fn pack(x: vec4u) -> u32 { return pack4xU8Clamp(x); }
    fn unpack(x: u32) -> vec4u { return unpack4xU8(x); }",
    reversible = [
        (0x03_02_01_00, Vec4::new(0, 1, 2, 3)),
        (0xff_fe_fd_fc, Vec4::new(252, 253, 254, 255)),
    ],
    irreversible = [
        // overflowing integers are clamped
        (
            0xff_ff_ff_ff,
            Vec4::new(0x100, 0x101, 0xff_ff02, 0xffff_ff03)
        ),
    ],
);

pack_unpack_test!(
    2x16snorm,
    "fn pack(x: vec2f) -> u32 { return pack2x16snorm(x); }
    fn unpack(x: u32) -> vec2f { return unpack2x16snorm(x); }",
    reversible = [
        (0x0001_0000, Vec2::new(0., 1. / 32767.)),
        (0x7fff_7ffe, Vec2::new(32766. / 32767., 32767. / 32767.)),
        (0x8002_8001, Vec2::new(-32767. / 32767., -32766. / 32767.)),
        // companion to the irreversible case
        (0x7fff_8001, Vec2::new(-1., 1.)),
    ],
    irreversible = [(0x7fff_8001, Vec2::new(-f32::INFINITY, f32::INFINITY)),],
);

pack_unpack_test!(
    2x16unorm,
    "fn pack(x: vec2f) -> u32 { return pack2x16unorm(x); }
    fn unpack(x: u32) -> vec2f { return unpack2x16unorm(x); }",
    reversible = [
        (0x0001_0000, Vec2::new(0., 1. / 65535.)),
        (0xffff_fffe, Vec2::new(65534. / 65535., 1.)),
    ],
    irreversible = [(0xffff_0000, Vec2::new(-f32::INFINITY, f32::INFINITY)),],
);

#[cfg(not(all(miri, target_arch = "aarch64")))] // avoid inline assembly
pack_unpack_test!(
    2x16float,
    "fn pack(x: vec2f) -> u32 { return pack2x16float(x); }
    fn unpack(x: u32) -> vec2f { return unpack2x16float(x); }",
    reversible = [
        (0x4000_3c00, Vec2::new(1.0, 2.0)),
        (0xbc00_3800, Vec2::new(0.5, -1.0)),
    ],
    irreversible = [],
);
