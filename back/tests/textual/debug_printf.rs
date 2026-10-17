use crate::assert_matches;

use pretty_assertions::assert_eq;

use naga::valid::ValidationError;
use naga_rust_back::Config;

use crate::{expect_validation_error, translate_body};

// -------------------------------------------------------------------------------------------------

fn function_calling_printf(fn_parameters: &str, printf_arguments: &str) -> String {
    format!(
        "enable wgpu_debug_printf;\n\
        fn f({fn_parameters}) {{\n\
            debugPrintf({printf_arguments});\n\
    }}"
    )
}

/// Test of escaping behavior, covering:
///
/// * String quoting, `"` and `\`
/// * printf format escapes, `%%`
/// * Rust format escapes, `{{` and `}}`
#[test]
fn escaping() {
    // Note: Naga v31 is implementing string unescaping/escaping poorly
    // (i.e. not at all in many cases); see <https://github.com/gfx-rs/wgpu/issues/10659>.
    // In order to avoid any Rust-language hazards, we are not attempting to follow this
    // behavior; we are treating the string value as if it had been parsed fully.
    // When Naga’s behavior is improved, this test will need to be updated.
    assert_eq!(
        translate_body(
            Config::new().debug_printf_destination_macro(Some("example")),
            &function_calling_printf(
                "value: u32",
                r#""%% \\ \" / {Hello}, %u! \\ \" / %%", value"#
            ),
        ),
        indoc::indoc! {r#"{
            example!("% \\\\ \\\" / {{Hello}}, {:}! \\\\ \\\" / %", value);
            return;
        }"#}
    );
}

#[test]
fn specifiers() {
    assert_eq!(
        translate_body(
            Config::new(),
            &function_calling_printf(
                "unsigned: u32, signed: i32, float: f32",
                "\"%d %i %u %o %x %X %12.3e %E %f %F %g %G\", \
                signed, signed, unsigned, unsigned, unsigned, unsigned, \
                float, float, float, float, float, float"
            ),
        ),
        indoc::indoc! {"{
            ::std::eprintln!(\"{:} {:} {:} {:o} {:x} {:X} {:12.3e} {:E} {:} {:} {:} {:}\", \
            signed, signed, unsigned, unsigned, unsigned, unsigned, \
                float, float, float, float, float, float);
            return;
        }"}
    );
}

#[test]
fn destination_default() {
    assert_eq!(
        translate_body(
            Config::new(),
            &function_calling_printf("value: u32", r#""hello %u", value"#),
        ),
        indoc::indoc! {r#"{
            ::std::eprintln!("hello {:}", value);
            return;
        }"#}
    );
}

#[test]
fn destination_custom() {
    assert_eq!(
        translate_body(
            Config::new().debug_printf_destination_macro(Some("log::debug")),
            &function_calling_printf("value: u32", r#""hello %u", value"#),
        ),
        indoc::indoc! {r#"{
            log::debug!("hello {:}", value);
            return;
        }"#}
    );
}

#[test]
fn disabled() {
    assert_eq!(
        translate_body(
            Config::new().debug_printf_destination_macro(None),
            &function_calling_printf("value: u32", r#""hello %u", value"#),
        ),
        indoc::indoc! {r#"{
            let _ = ::naga_rust_rt::format_args!("hello {:}", value);
            return;
        }"#}
    );
}

// The following tests are tests of Naga validation, not ours; they demonstrate that we
// don’t need to handle these cases. They match the error not to ensure correctness of the
// error information, but to ensure that they aren’t getting an unrelated error.

#[test]
fn invalid_incomplete() {
    let error = expect_validation_error(&function_calling_printf(
        "value: u32",
        r#""hello %", value"#,
    ));
    assert_matches!(
        error.as_inner(),
        ValidationError::Function {
            handle: _,
            name: _,
            source: naga::valid::FunctionError::InvalidDebugPrintfSpecifier(_),
        }
    );
}

#[test]
fn invalid_nonsense_specifier() {
    let error = expect_validation_error(&function_calling_printf(
        "value: u32",
        r#""hello %{}", value"#,
    ));
    assert_matches!(
        error.as_inner(),
        ValidationError::Function {
            handle: _,
            name: _,
            source: naga::valid::FunctionError::InvalidDebugPrintfSpecifier(_),
        }
    );
}

#[test]
fn invalid_too_few_arguments() {
    let error = expect_validation_error(&function_calling_printf("value: u32", r#""hello %u""#));
    assert_matches!(
        error.as_inner(),
        ValidationError::Function {
            handle: _,
            name: _,
            source: naga::valid::FunctionError::WrongDebugPrintfArgumentCount(0, 1),
        }
    );
}

#[test]
fn invalid_too_many_arguments() {
    let error = expect_validation_error(&function_calling_printf(
        "value: u32",
        r#""hello %u", value, value"#,
    ));
    assert_matches!(
        error.as_inner(),
        ValidationError::Function {
            handle: _,
            name: _,
            source: naga::valid::FunctionError::WrongDebugPrintfArgumentCount(2, 1),
        }
    );
}

/// If this wasn’t caught in validation, it would become an unimplemented trait error.
#[test]
fn invalid_type_mismatch_float_as_integer() {
    let error = expect_validation_error(&function_calling_printf(
        "value: f32",
        r#""hello %x", value"#,
    ));
    assert_matches!(
        error.as_inner(),
        ValidationError::Function {
            handle: _,
            name: _,
            source: naga::valid::FunctionError::InvalidDebugPrintfArgument {
                argument: _,
                specifier,
                actual
            },
        }
        if specifier == "x" && actual == "f32"
    );
}

/// If this wasn’t caught in validation, it would become an unimplemented trait error.
#[test]
fn invalid_type_mismatch_integer_as_float() {
    let error = expect_validation_error(&function_calling_printf(
        "value: i32",
        r#""hello %e", value"#,
    ));
    assert_matches!(
        error.as_inner(),
        ValidationError::Function {
            handle: _,
            name: _,
            source: naga::valid::FunctionError::InvalidDebugPrintfArgument {
                argument: _,
                specifier,
                actual
            },
        }
        if specifier == "e" && actual == "i32"
    );
}

/// This is part of Vulkan’s syntax, but Naga doesn’t permit it and we don’t yet implement it.
/// If Naga starts allowing it, we need to too.
#[test]
fn invalid_vector_specifier() {
    let error = expect_validation_error(&function_calling_printf(
        "value: f32",
        r#""hello %v4f", vec4(value)"#,
    ));
    assert_matches!(
        error.as_inner(),
        ValidationError::Function {
            handle: _,
            name: _,
            source: naga::valid::FunctionError::InvalidDebugPrintfSpecifier(specifier),
        }
        if specifier == "v"
    );
}

/// Check that not using the vector specifier doesn’t allow passing a vector argument.
#[test]
fn invalid_vector_argument() {
    let error = expect_validation_error(&function_calling_printf(
        "value: f32",
        r#""hello %f", vec4(value)"#,
    ));
    assert_matches!(
        error.as_inner(),
        ValidationError::Function {
            handle: _,
            name: _,
            source: naga::valid::FunctionError::InvalidDebugPrintfArgument {
                argument: _,
                specifier,
                actual
            },
        }
        if specifier == "f" && actual == "vec4<f32>"
    );
}
