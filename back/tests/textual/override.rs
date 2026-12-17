use pretty_assertions::assert_eq;

use naga_rust_back::Config;

use crate::translate;

// -------------------------------------------------------------------------------------------------

/// Note that even though we avoid failing the translation, rustc still won’t accept this.
/// Ideally we could express this in a way that only panics on usage.
#[test]
fn override_without_initializer_allowed() {
    assert_eq!(
        translate(Config::new().allow_unimplemented(true), r"override X: i32;"),
        indoc::indoc! {r#"
            const X: ::naga_rust_rt::Scalar<i32> = ::naga_rust_rt::panic!("this shader function uses a feature which cannot yet be translated to Rust, override declarations without initializers");
        "#}
    );
}

#[test]
fn override_without_initializer_disallowed() {
    let error = crate::expect_error(
        Config::new().allow_unimplemented(false),
        r"override X: i32;",
    );

    assert_eq!(
        error.to_string(),
        "not yet implemented for Rust: override declarations without initializers"
    );
}
