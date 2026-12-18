//! Tests of function calls from outside and inside.

use naga_rust_embed::rt::Vec4;
use naga_rust_embed::wgsl;

#[test]
fn call_entry_point() {
    wgsl!(
        r"@fragment
        fn frag(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
            return position + 1.0;
        }"
    );
    assert_eq!(
        frag(Vec4::new(1.0, 2.0, 0.0, 0.0)),
        Vec4::new(2.0, 3.0, 1.0, 1.0)
    );
}

#[test]
fn function_call() {
    wgsl!(
        r"
        fn func0() -> i32 {
            return 10;
        }
        fn func1(x: i32) -> i32 {
            return x * 3;
        }
        fn func2(x: i32, y: i32) -> i32 {
            return x + y;
        }
        fn funcs() -> i32 {
            return func0() + func1(2) + func2(1000, 6000);
        }
        "
    );

    assert_eq!(funcs(), 7016);
}

/// When `global_struct` is in use, calls to other functions in the shader must use
/// `self` syntax.
#[test]
fn function_call_with_self() {
    wgsl!(
        global_struct = Globals,
        r"
        var<private> foo: i32 = 1234;
        fn inner() -> i32 {
            return foo;
        }
        fn outer() -> i32 {
            return inner();
        }
        "
    );

    assert_eq!(Globals::new().outer(), 1234);
}
