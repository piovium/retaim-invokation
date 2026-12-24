// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later

#[allow(unsafe_code)]
fn main() {
    let protoc = protoc_bin_vendored::protoc_bin_path().expect("vendored protoc binary");
    // SAFETY: single-threaded build script before prost_build spawns protoc.
    unsafe {
        std::env::set_var("PROTOC", protoc);
    }

    let proto_dir = "../../proto";
    let protos = [
        "../../proto/enums.proto",
        "../../proto/action.proto",
        "../../proto/preview.proto",
        "../../proto/state.proto",
        "../../proto/mutation.proto",
        "../../proto/notification.proto",
        "../../proto/rpc.proto",
    ];
    for p in &protos {
        println!("cargo:rerun-if-changed={p}");
    }

    prost_build::Config::new()
        .compile_protos(&protos, &[proto_dir])
        .expect("failed to compile genius-invokation protos");
}
