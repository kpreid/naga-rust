use std::cell::RefCell;

use naga_rust_embed::wgsl;

#[test]
fn debug_printf() {
    // TODO: Add further testing of special characters after
    // <https://github.com/gfx-rs/wgpu/issues/10659> is fixed.

    thread_local! {
        static LOG: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    }

    macro_rules! my_log {
        ($($arg:tt)*) => {
            LOG.with(|log| {
                log.borrow_mut().push(format!($($arg)*));
            });
        }
    }

    _ = LOG.take();

    wgsl! {
        debug_printf_destination_macro = my_log,
        r#"enable wgpu_debug_printf;
        fn f(integer: u32, float: f32) {
            debugPrintf("%% {Hello}, %u %06x %e! %%", integer, integer, float);
        }"#
    };

    f(0x1000, 1000.0);

    assert_eq!(
        LOG.take(),
        vec!["% {Hello}, 4096 001000 1e3! %".to_string()]
    )
}

/// Functions can be called even if other functions in the same shader use unimplemented features.
#[test]
fn unimplemented_feature_not_called() {
    wgsl!(
        allow_unimplemented = true,
        "
        fn f() {
            storageBarrier();
        }
        fn g() -> i32 {
            return 1234;
        }
        "
    );

    assert_eq!(g(), 1234);
}

#[test]
#[should_panic = "not implemented: this shader function contains a feature which cannot yet be translated to Rust, barriers"]
fn unimplemented_feature_panic() {
    wgsl!(
        allow_unimplemented = true,
        "fn f() {
            storageBarrier();
        }"
    );

    f();
}
