//! Tests of `override` declarations.

use naga_rust_embed::rt::Scalar;
use naga_rust_embed::wgsl;

#[test]
fn override_with_initializer() {
    wgsl! { "
        override X: f32 = 1234.0;
        fn get_x() -> f32 {
            return X;
        }
    " }

    assert_eq!(X, Scalar(1234.0));
    assert_eq!(get_x(), 1234.0);
}

// Overrides without initializers do not compile, even with `allow_unimplemented`,
// and thus are not found in this test suite. In order to support them, we will need to
// have a way to provide the override values. Const generics?

// TODO: Implement and add tests for arrays with overridable sizes.
