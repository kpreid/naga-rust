//! Built-in functions which are neither macro-generated for multiple vector/matrix sizes,
//! nor closely tied to the data types themselves in any other way.

#![allow(
    non_snake_case,
    // TODO: reconsider this API choice.
    reason = "using WGSL names rather than customizing in complex cases"
)]

use core::ops;

// Note we don’t yet *expose* f16 of any flavor; this is just an implementation detail.
use half::f16;

use crate::{Mat2x2, Mat3x3, Scalar, Vec2, Vec4};

// -------------------------------------------------------------------------------------------------

impl Scalar<u32> {
    /// As per WGSL [`unpack4x8snorm()`](https://www.w3.org/TR/2026/CRD-WGSL-20261128/#unpack4x8snorm-builtin).
    #[inline]
    pub fn unpack4x8snorm(self) -> Vec4<f32> {
        #[inline]
        fn convert(value: u32) -> f32 {
            ((value as i8) as f32 / 127.0).max(-1.0)
        }

        Vec4::new(
            convert(self.0),
            convert(self.0 >> 8),
            convert(self.0 >> 16),
            convert(self.0 >> 24),
        )
    }

    /// As per WGSL [`unpack4x8unorm()`](https://www.w3.org/TR/2026/CRD-WGSL-20261128/#unpack4x8unorm-builtin).
    #[inline]
    pub fn unpack4x8unorm(self) -> Vec4<f32> {
        #[inline]
        fn convert(value: u32) -> f32 {
            (value & 0xFF) as f32 / 255.0
        }

        Vec4::new(
            convert(self.0),
            convert(self.0 >> 8),
            convert(self.0 >> 16),
            convert(self.0 >> 24),
        )
    }

    /// As per WGSL [`unpack4xI8()`](https://www.w3.org/TR/2026/CRD-WGSL-20261128/#unpack4xI8-builtin).
    #[inline]
    pub fn unpack4xI8(self) -> Vec4<i32> {
        #[inline]
        fn convert(value: u32) -> i32 {
            value as i8 as i32
        }

        Vec4::new(
            convert(self.0),
            convert(self.0 >> 8),
            convert(self.0 >> 16),
            convert(self.0 >> 24),
        )
    }

    /// As per WGSL [`unpack4xU8()`](https://www.w3.org/TR/2026/CRD-WGSL-20261128/#unpack4xU8-builtin).
    #[inline]
    pub fn unpack4xU8(self) -> Vec4<u32> {
        #[inline]
        fn convert(value: u32) -> u32 {
            value & 0xFF
        }

        Vec4::new(
            convert(self.0),
            convert(self.0 >> 8),
            convert(self.0 >> 16),
            convert(self.0 >> 24),
        )
    }

    /// As per WGSL [`unpack2x16snorm()`](https://www.w3.org/TR/2026/CRD-WGSL-20261128/#unpack2x16snorm-builtin).
    #[inline]
    pub fn unpack2x16snorm(self) -> Vec2<f32> {
        #[inline]
        fn convert(value: u32) -> f32 {
            ((value as i16) as f32 / 32767.0).max(-1.0)
        }

        Vec2::new(convert(self.0), convert(self.0 >> 16))
    }

    /// As per WGSL [`unpack2x16unorm()`](https://www.w3.org/TR/2026/CRD-WGSL-20261128/#unpack2x16unorm-builtin).
    #[inline]
    pub fn unpack2x16unorm(self) -> Vec2<f32> {
        #[inline]
        fn convert(value: u32) -> f32 {
            (value & 0xFFFF) as f32 / 65535.0
        }

        Vec2::new(convert(self.0), convert(self.0 >> 16))
    }

    /// As per WGSL [`unpack2x16float()`](https://www.w3.org/TR/2026/CRD-WGSL-20261128/#unpack2x16float-builtin).
    #[inline]
    pub fn unpack2x16float(self) -> Vec2<f32> {
        #[inline]
        fn convert(value: u32) -> f32 {
            f16::from_bits(value as u16).to_f32()
        }

        Vec2::new(convert(self.0), convert(self.0 >> 16))
    }
}

impl Vec2<f32> {
    /// As per WGSL [`pack2x16snorm()`](https://www.w3.org/TR/2026/CRD-WGSL-20261128/#pack2x16snorm-builtin).
    #[inline]
    pub fn pack2x16snorm(self) -> Scalar<u32> {
        #[inline]
        fn convert(value: f32) -> u32 {
            ((0.5 + value.clamp(-1., 1.) * 32767.0).floor() as i16).cast_unsigned() as u32
        }
        Scalar(convert(self.x) | (convert(self.y) << 16))
    }

    /// As per WGSL [`pack2x16unorm()`](https://www.w3.org/TR/2026/CRD-WGSL-20261128/#pack2x16unorm-builtin).
    #[inline]
    pub fn pack2x16unorm(self) -> Scalar<u32> {
        #[inline]
        fn convert(value: f32) -> u32 {
            (0.5 + value * 65535.0).floor() as u16 as u32
        }
        Scalar(convert(self.x) | (convert(self.y) << 16))
    }

    /// As per WGSL [`pack2x16float()`](https://www.w3.org/TR/2026/CRD-WGSL-20261128/#pack2x16float-builtin).
    #[inline]
    pub fn pack2x16float(self) -> Scalar<u32> {
        #[inline]
        fn convert(value: f32) -> u32 {
            f16::from_f32(value).to_bits() as u32
        }

        Scalar(convert(self.x) | (convert(self.y) << 16))
    }
}

impl Vec4<f32> {
    /// As per WGSL [`pack4x8snorm()`](https://www.w3.org/TR/2026/CRD-WGSL-20261128/#pack4x8snorm-builtin).
    #[inline]
    pub fn pack4x8snorm(self) -> Scalar<u32> {
        #[inline]
        fn convert(value: f32) -> u8 {
            (0.5 + value.clamp(-1.0, 1.0) * 127.0).floor() as i8 as u8
        }

        Scalar(u32::from_le_bytes([
            convert(self.x),
            convert(self.y),
            convert(self.z),
            convert(self.w),
        ]))
    }

    /// As per WGSL [`pack4x8unorm()`](https://www.w3.org/TR/2026/CRD-WGSL-20261128/#pack4x8unorm-builtin).
    #[inline]
    pub fn pack4x8unorm(self) -> Scalar<u32> {
        #[inline]
        fn convert(value: f32) -> u8 {
            (0.5 + value * 255.0) as u8
        }

        Scalar(u32::from_le_bytes([
            convert(self.x),
            convert(self.y),
            convert(self.z),
            convert(self.w),
        ]))
    }
}

impl Vec4<i32> {
    /// As per WGSL [`pack4xI8()`](https://www.w3.org/TR/2026/CRD-WGSL-20261128/#pack4xI8-builtin).
    #[inline]
    pub fn pack4xI8(self) -> Scalar<u32> {
        Scalar(u32::from_le_bytes([
            self.x as u8,
            self.y as u8,
            self.z as u8,
            self.w as u8,
        ]))
    }

    /// As per WGSL [`pack4xI8Clamp()`](https://www.w3.org/TR/2026/CRD-WGSL-20261128/#pack4xI8Clamp-builtin).
    #[inline]
    pub fn pack4xI8Clamp(self) -> Scalar<u32> {
        self.map(|component| component.clamp(i8::MIN as i32, i8::MAX as i32))
            .pack4xI8()
    }
}

impl Vec4<u32> {
    /// As per WGSL [`pack4xU8()`](https://www.w3.org/TR/2026/CRD-WGSL-20261128/#pack4xU8-builtin).
    #[inline]
    pub fn pack4xU8(self) -> Scalar<u32> {
        Scalar(u32::from_le_bytes([
            self.x as u8,
            self.y as u8,
            self.z as u8,
            self.w as u8,
        ]))
    }

    /// As per WGSL [`pack4xU8Clamp()`](https://www.w3.org/TR/2026/CRD-WGSL-20261128/#pack4xU8Clamp-builtin).
    #[inline]
    pub fn pack4xU8Clamp(self) -> Scalar<u32> {
        self.map(|c| c.clamp(0, u8::MAX as u32)).pack4xU8()
    }
}

// -------------------------------------------------------------------------------------------------

impl<T> Mat2x2<T> {
    /// As per WGSL [`determinant()`](https://www.w3.org/TR/2026/CRD-WGSL-20261128/#determinant-builtin).
    #[inline]
    pub fn determinant(self) -> Scalar<T>
    where
        T: Copy + ops::Mul<Output = T> + ops::Sub<Output = T>,
    {
        Scalar(self.x.x * self.y.y - self.x.y * self.y.x)
    }
}

impl<T> Mat3x3<T> {
    /// As per WGSL [`determinant()`](https://www.w3.org/TR/2026/CRD-WGSL-20261128/#determinant-builtin).
    #[inline]
    pub fn determinant(self) -> Scalar<T>
    where
        T: Copy + ops::Mul<Output = T> + ops::Add<Output = T> + ops::Sub<Output = T>,
    {
        Scalar(
            self.x.x * self.y.y * self.z.z
                + self.x.y * self.y.z * self.z.x
                + self.x.z * self.y.x * self.z.y
                - self.x.z * self.y.y * self.z.x
                - self.x.y * self.y.x * self.z.z
                - self.x.x * self.y.z * self.z.y,
        )
    }
}
