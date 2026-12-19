//! Tests of `global_struct` or its absence, and the translation of global variables
//! and the resource interface.

use naga_rust_embed::rt::{Mat2x2, Scalar, Vec2};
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

/// Methods must be given `&mut self` when needed to write to globals.
#[test]
fn mutate() {
    #![expect(clippy::needless_borrow)]

    wgsl! {
        global_struct = Globals,
        r"
        var<private> foo: i32 = 1;
        fn write(value: i32) {
            foo = value;
        }
        fn write_indirect(value: i32) {
            write(value);
        }
        fn read() -> i32 {
            return foo;
        }
        "
    }

    // The `&g`s prove that we don’t have `&mut self` where *not* necessary.
    let mut g = Globals::new();
    assert_eq!((&g).read(), 1);
    g.write(2);
    assert_eq!((&g).read(), 2);
    g.write_indirect(3);
    assert_eq!((&g).read(), 3);
}

/// Testing implicit zero initialization thoroughly because it is the place where we
/// require that zero values are constants.
mod implicit_zero {
    use super::*;

    #[test]
    fn bool() {
        wgsl! {
            global_struct = Globals,
            "var<private> x: bool;"
        }
        assert_eq!(Globals::new().x, Scalar(false));
    }

    #[test]
    fn scalar() {
        wgsl! {
            global_struct = Globals,
            "var<private> x: i32;"
        }
        assert_eq!(Globals::new().x, Scalar(0));
    }

    #[test]
    fn vector() {
        wgsl! {
            global_struct = Globals,
            "var<private> x: vec2<i32>;"
        }
        assert_eq!(Globals::new().x, Vec2::new(0, 0));
    }

    #[test]
    fn matrix() {
        wgsl! {
            global_struct = Globals,
            "var<private> x: mat2x2<f32>;"
        }
        assert_eq!(
            Globals::new().x,
            Mat2x2::new(Vec2::new(0., 0.), Vec2::new(0., 0.))
        );
    }

    #[test]
    fn array() {
        wgsl! {
            global_struct = Globals,
            "var<private> x: array<i32, 3>;"
        }
        assert_eq!(Globals::new().x, [Scalar(0); 3]);
    }

    #[cfg(false)] // TODO: struct zero initialization not implemented yet
    #[test]
    fn r#struct() {
        wgsl! {
            global_struct = Globals,
            "
            struct Foo {
                a: i32,
                b: f32,
            }
            var<private> x: Foo;
            "
        }
        assert_eq!(Globals::new().x, Foo { a: 0, b: 0. });
    }
}
