# Changelog for `naga-rust-rt`

## 0.5.0 (Unreleased)

### Added

* `Zero` trait, replacing our use of `Default` to represent zero values.
  `num_traits::{Zero, ConstZero}` are still implemented too.
* `Mat*` types now have a `ZERO` constant and implementations of the zero traits.
* `assert_naga_rust_rt_version()` allows checking the version in use.
  This will be used to catch incompatibilities between the `naga-rust-back` version and the `naga-rust-rt` version.
* `{Mat2x2, Mat3x3}::determinant()`
* `Vec*::count_leading_zeros()`
* `Vec*::count_one_bits()`
* `Vec*::count_trailing_zeros()`
* `Vec*::extract_bits()`
* `Vec*::insert_bits()`
* `Vec*::inverse_sqrt()`
* `Vec*::log()`
* `Vec*::pack*()`
* `Vec*::quantize_to_f16()`
* `Vec*::reverse_bits()`
* `Vec*::select_s()`
* `Vec*::step()`
* `Vec*::unpack*()`

### Changed

* `zero()` is now a `const fn`, enabling zero initialization of global variables.
  It no longer uses the `Default` trait, but our `Zero` trait.
* Renamed `Vec*::select()` to `select_v()`

## 0.4.1 (2026-12-05)

### Added

* `std::fmt` trait implementations for `Scalar<T>` where T is a Rust numeric or pointer type.

## 0.4.0 (2026-07-31)

### Changed

* `Vec*::mix()` has been replaced by two methods, `mix_vector()` and `mix_scalar()`.

## 0.3.0 (2026-07-27)

### Added

* `Vec*::from_array()`
* `Vec*::to_array()`
* `Mat*::from_column_arrays()`
* `Mat*::to_column_arrays()`
* Implementations of [`bytemuck` v1](https://docs.rs/bytemuck/1/bytemuck/)’s traits for our scalar, vector, and matrix types, with `features = ["bytemuck"]`.

## 0.2.0 (2026-05-14)

### Added

* Matrix types.
* `texture` module with `Texture` and `Sampler` structs, for providing textures to shaders.
* Many miscellaneous methods and trait implementations.

## 0.1.0 (2025-03-25)

Initial public release.
