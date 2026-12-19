//! Tests of `global_struct` or its absence, and the translation of global variables
//! and the resource interface.

use naga_rust_embed::rt::{Scalar, Vec2};
use naga_rust_embed::wgsl;

#[test]
fn uniform_binding() {
    wgsl!(
        resource_struct = Resources,
        r"
        struct Uniforms {
            @location(0) x: f32,
            @location(1) y: f32,
        };

        @group(0) @binding(0) var<uniform> ub: Uniforms;

        fn main() -> vec2<f32> {
            return vec2(ub.x, ub.y);
        }
    "
    );

    assert_eq!(
        Resources {
            ub: Uniforms { x: 1.0, y: 2.0 }
        }
        .main(),
        Vec2::new(1.0, 2.0)
    )
}

#[test]
fn both_globals_and_resources() {
    // The additional module is as a proof that `public_items` works.
    // Note that there is also a test for this in the textual tests, but that doesn’t help
    // if the test is wrong.
    mod stuff {
        super::wgsl!(
            global_struct = Globals,
            resource_struct = Resources,
            public_items = true,
            r"
            @group(0) @binding(0) var<uniform> foo: i32;
            var<private> bar: i32 = 1;
            struct Struct { value: i32 }
            fn combine() -> Struct {
                return Struct(foo + bar);
            } 
            "
        );
    }

    assert_eq!(
        stuff::Globals::new(&stuff::Resources { foo: Scalar(100) }).combine(),
        stuff::Struct { value: 101 }
    );
}

/// If `include_functions` is disabled, then the checks for a missing `global_struct`
/// should also be disabled.
#[test]
fn omitting_functions_also_allows_omitting_globals() {
    wgsl!(
        include_functions = false,
        r"
        const FOO_INIT: i32 = 1;
        var<private> foo: i32 = FOO_INIT;
        fn get_global() -> i32 { return foo; }
        "
    );

    assert_eq!(FOO_INIT, Scalar(1));
}

/// If `include_functions` is disabled, then the checks for a missing `resource_struct`
/// should also be disabled.
#[test]
fn omitting_functions_also_allows_omitting_resources() {
    wgsl!(
        include_functions = false,
        r"
        struct Uniforms {
            foo: i32,
        }
        @group(0) @binding(0) var<uniform> uniforms: Uniforms;
        fn get_uniform() -> i32 { return uniforms.foo; }
        "
    );

    type _Exists = Uniforms;
}
