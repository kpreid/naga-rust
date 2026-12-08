//! Tests of the exact source text produced by the Rust backend.

#![allow(clippy::needless_pass_by_value)]

use core::error::Error as ErrorTrait;
use core::fmt;

use naga::front::wgsl::{Frontend, Options};

use naga_rust_back::Config;

// -------------------------------------------------------------------------------------------------

mod control_flow;
mod debug_printf;
mod functions;
mod globals;
mod misc;
mod r#override;
mod structs;

// -------------------------------------------------------------------------------------------------

fn parse_wgsl(wgsl_source_text: &str) -> Result<naga::Module, Box<dyn ErrorTrait>> {
    let options = Options {
        parse_doc_comments: true,
        capabilities: naga_rust_back::CAPABILITIES,
    };
    let module: naga::Module = Frontend::new_with_options(options).parse(wgsl_source_text)?;
    Ok(module)
}

fn validate(
    module: &naga::Module,
) -> Result<naga::valid::ModuleInfo, Box<naga::WithSpan<naga::valid::ValidationError>>> {
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga_rust_back::CAPABILITIES,
    )
    .subgroup_stages(naga::valid::ShaderStages::all())
    .subgroup_operations(naga::valid::SubgroupOperationSet::all())
    .validate(module)
}

fn parse_and_validate_wgsl(
    wgsl_source_text: &str,
) -> Result<(naga::Module, naga::valid::ModuleInfo), Box<dyn ErrorTrait>> {
    let module = parse_wgsl(wgsl_source_text)?;
    let module_info: naga::valid::ModuleInfo = validate(&module)?;
    Ok((module, module_info))
}

/// Translate a module, panicking on error and stripping out the version check.
fn translate(config: Config, wgsl_source_text: &str) -> String {
    fn inner(config: Config, wgsl_source_text: &str) -> Result<String, Box<dyn ErrorTrait>> {
        let (module, module_info) = parse_and_validate_wgsl(wgsl_source_text)?;
        Ok(naga_rust_back::write_string(&module, &module_info, config)?)
    }

    let translated_source = match inner(config, wgsl_source_text) {
        Ok(translated_source) => translated_source,
        Err(e) => panic!("{}", ErrorChain(&*e)),
    };

    // Remove the version check, because we don’t want it to be repeated in every textual test.
    let version_assertion = format!(
        "const _: () = ::naga_rust_rt::assert_naga_rust_rt_version([{major}u32, {minor}u32, {patch}u32]);\n",
        major = naga_rust_back::RUNTIME_VERSION_COMPONENTS[0],
        minor = naga_rust_back::RUNTIME_VERSION_COMPONENTS[1],
        patch = naga_rust_back::RUNTIME_VERSION_COMPONENTS[2],
    );
    translated_source
        .strip_prefix(&version_assertion)
        .expect("Rust source should start with a version assertion")
        .to_owned()
}

/// Translate a function body, panicking on error or if there is more than one function.
fn translate_body(config: Config, wgsl_source_text: &str) -> String {
    fn inner(config: Config, wgsl_source_text: &str) -> Result<String, Box<dyn ErrorTrait>> {
        let (module, module_info) = parse_and_validate_wgsl(wgsl_source_text)?;
        Ok(naga_rust_back::translate_function_body_only_for_testing(
            &module,
            &module_info,
            &config,
        )?)
    }

    match inner(config, wgsl_source_text) {
        Ok(translated_source) => translated_source,
        Err(e) => panic!("{}", ErrorChain(&*e)),
    }
}

#[track_caller]
fn expect_error(config: Config, wgsl_source_text: &str) -> naga_rust_back::Error {
    let module: naga::Module = Frontend::new()
        .parse(wgsl_source_text)
        .expect("translation error, not parse error");
    let module_info: naga::valid::ModuleInfo =
        validate(&module).expect("our error, not Naga error");

    match naga_rust_back::write_string(&module, &module_info, config) {
        Ok(_) => panic!("expected error, but got success"),
        Err(e) => e,
    }
}

/// Assert there is a Naga validation error.
///
/// This is used to confirm we *don’t* need to handle specific cases.
#[track_caller]
fn expect_validation_error(
    wgsl_source_text: &str,
) -> Box<naga::WithSpan<naga::valid::ValidationError>> {
    let module: naga::Module = Frontend::new()
        .parse(wgsl_source_text)
        .expect("validation error, not parse error");
    validate(&module).expect_err("Naga validation error")
}

// TODO: When MSRV ≥ 1.96, use `std::assert_matches!` instead of this definition.
macro_rules! assert_matches {
    ($scrutinee:expr, $($pattern_and_guard:tt)*) => {
        match $scrutinee {
            $($pattern_and_guard)* => {}
            unmatched => panic!(
                "did not match {unmatched:?} against {pattern}",
                pattern = stringify!($($pattern_and_guard)*),
            )
        }
    }
}
pub(crate) use assert_matches;

// -------------------------------------------------------------------------------------------------

/// Formatting wrapper which prints an [`Error`] together with its `source()` chain.
///
/// We bother to do this for tests because it is way more legible than `unwrap()`'s Debug format.
/// Note that the same code exists in `naga-rust-macros` for user facing error reporting.
#[derive(Clone, Copy, Debug)]
struct ErrorChain<'a>(&'a (dyn ErrorTrait + 'a));

impl fmt::Display for ErrorChain<'_> {
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        format_error_chain(fmt, self.0)
    }
}

fn format_error_chain(
    fmt: &mut fmt::Formatter<'_>,
    mut error: &(dyn ErrorTrait + '_),
) -> fmt::Result {
    write!(fmt, "{error}")?;
    while let Some(source) = error.source() {
        error = source;
        write!(fmt, "\n↳ {error}")?;
    }

    Ok(())
}
