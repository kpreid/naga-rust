fn real_version() -> [u32; 3] {
    [
        env!("CARGO_PKG_VERSION_MAJOR").parse().unwrap(),
        env!("CARGO_PKG_VERSION_MINOR").parse().unwrap(),
        env!("CARGO_PKG_VERSION_PATCH").parse().unwrap(),
    ]
}

#[test]
fn equal_succeeds() {
    naga_rust_rt::assert_naga_rust_rt_version(real_version());
}

#[test]
fn lower_patch_version_succeeds() {
    let [major, minor, mut patch] = real_version();
    patch = patch.saturating_sub(1);
    naga_rust_rt::assert_naga_rust_rt_version([major, minor, patch]);
}

#[test]
#[should_panic = "incompatible naga-rust-rt version"]
fn higher_patch_version_fails() {
    let [major, minor, mut patch] = real_version();
    patch += 1;
    naga_rust_rt::assert_naga_rust_rt_version([major, minor, patch]);
}

#[test]
#[should_panic = "incompatible naga-rust-rt version"]
fn higher_minor_version_fails() {
    let [major, mut minor, patch] = real_version();
    minor += 1;
    naga_rust_rt::assert_naga_rust_rt_version([major, minor, patch]);
}

#[test]
#[should_panic = "incompatible naga-rust-rt version"]
fn higher_major_version_fails() {
    let [mut major, minor, patch] = real_version();
    major += 1;
    naga_rust_rt::assert_naga_rust_rt_version([major, minor, patch]);
}
