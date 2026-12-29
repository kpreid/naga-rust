# Changelog for `naga-rust-back`

## 0.6.0 (Unreleased)

### Added

* Shader-defined structs implement the `naga_rust_rt::Zero` trait.
  This allows shader variables to implicitly zero-initialize them, as in this WGSL example:

  ```wgsl
  struct Foo { x: i32 }
  var<private> foo: Foo;
  ```
* More built-in functions are supported:
    * `countLeadingZeros()`
    * `countOneBits()`
    * `countTrailingZeros()`
    * `determinant()` for 2×2 and 3×3 matrices
    * `extractBits()`
    * `insertBits()`
    * `inverseSqrt()`
    * `log()`
    * `pack*()`
    * `quantizeToF16()`
    * `reverseBits()`
    * `step()`
    * `unpack*()`

### Changed

* Translated code requires `naga-rust-rt` version 0.6.0 or later.
* The name `resources` is no longer reserved as if it were a keyword.

## 0.5.1 (2026-12-17)

### Added

* Partial support for pipeline-overridable constants (`override` in WGSL).
    * Each override declaration must have an initializer.
    * Overriding the value is not supported; they are always treated like non-overridable constants.
    * Arrays with overridable sizes are still not supported.

## 0.5.0 (2026-12-05)

### Added

* Doc comments (as recognized by Naga frontends) may now be translated to Rust by setting the `include_documentation` option.
  For compatibility, to avoid generating broken doc-tests, this option defaults to `false`.
* “Debug printf” statements may now be translated to Rust.
  By default, they are printed with `eprintln!()`, but this may be changed by setting the `debug_printf_destination_macro` option.

### Changed

* Uses Naga v31 instead of v30.
* Translated code requires `naga-rust-rt` version 0.4.1 or later.
* The API now separates translating the shader from writing the Rust program text.
  * `Writer` has been renamed to `Translator`.
  * `Writer::write()` is now `Translator::translate_module()`, which returns a `Rust` value
    that can be formatted to the Rust source text that would previously be written.

    For example, you can replace the v0.4 code

    ```rust
    writer.write(&mut output, module, info)?;
    ```

    with v0.5 code

    ```rust
    write!(output, "{}", translator.translate_module(module, info)?)?;
    ```

    or if a `String` is desired,

    ```rust
    let output = translator.translate_module(module, info)?.to_string();
    ```

### Removed

* Entry point functions no longer receive automatically generated documentation stating that they are entry points.
* `Error` no longer has the `FmtError` variant and cannot be converted from `core::fmt::Error`.

## 0.4.0 (2026-07-31)

### Fixed

* `mix()` with 3 vector arguments no longer fails to compile.
* `textureLoad()` with `u32` coordinates now succeeds instead of generating a type error.
* The visibility of the `global_struct` and `resource_struct` is now controlled by `Config::public_items()` instead of always being private.

## 0.3.0 (2026-07-27)

This release focuses on expanding to a new use case: sharing declarations between Rust and shaders, without actually executing shader functions as Rust.
You can now ask for structs and constants, but not functions, to be translated, and derive traits on those Rust structs.

**Caveat:** We do not yet ensure that the layout of structs containing `vec3`s is correct.

### Added

* `Config::include_functions()`, if disabled, allows translating only `struct`s and `const`s.
* `Config::rule()` allows customizing the translation of specific parts of the shader code.
  Currently available:
  * Adding `#[derive]` to selected structs.
  * Adding `#[inline]` to selected functions.

### Changed

* The `naga` version is now 30.

## 0.2.0 (2026-05-14)

### Added

* Support for matrices.
* Support for texture loads (but not yet filtering).
* Support for `continuing` and `break if` control flow.
* Support for boolean vector functions `any()`, `all()`, and `select()`.
* Partial support for additional math functions, such as `cross()` and `smoothstep()`.
* Support for bit shifts.
* Structs defined in shader code now have their constructor functions (`::new()` in Rust).
* `Config::allow_unimplemented` allows ignoring unsupported features by panicking when they are used instead of refusing to translate.
* `Config::resource_struct` allows passing uniforms and textures to the shader.

### Changed

* The signatures of generated functions have been changed; whenever the shader code has a parameter `x: T` where `T` is some scalar or vector type, the generated code now uses `x: impl Into<T>`. (This allows passing arrays as arguments where vectors are wanted.)
* In some cases such as accessing constants, the type of scalars such as `f32` will be translated to `naga_rust_rt::Scalar<f32>` instead of Rust `f32`.

## 0.1.0 (2025-03-25)

Initial public release.
