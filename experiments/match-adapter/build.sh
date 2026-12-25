#!/usr/bin/env bash
set -euo pipefail
here=$(dirname "$(realpath "$0")")
root=$(git -C "$here" rev-parse --show-toplevel)
v7="$root/runs/adapter-v7"
rev=ec436c70e822c9275802e5aa34f35afa55e6865c
if [[ ! -e "$v7" ]]; then
    git -C "$root" worktree add --detach "$v7" "$rev"
fi
[[ $(git -C "$v7" rev-parse HEAD) == "$rev" ]] || exit 1
if git -C "$v7" diff --quiet HEAD; then
    git -C "$v7" apply "$here/sampler.patch"
fi
# Compare against a temporary index so an unrelated local change cannot
# silently become part of the experiment, even on subsequent builds.
tmp=$(mktemp -d)
trap 'rm -f "$tmp/index"; rmdir "$tmp"' EXIT
(
    export GIT_INDEX_FILE="$tmp/index"
    git -C "$v7" read-tree HEAD
    git -C "$v7" apply --cached "$here/sampler.patch"
    git -C "$v7" diff --exit-code --quiet
)
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$root/target/adapter-v7}"
export PYO3_PYTHON="${PYO3_PYTHON:-$(command -v python)}"
cargo build --locked --release --manifest-path "$v7/crates/retaim-py/Cargo.toml"
cargo build --locked --release --manifest-path "$here/Cargo.toml"
mkdir -p "$root/runs/adapter-lib"
ln -sfn "$(realpath "$CARGO_TARGET_DIR/release/lib_retaim_native.so")" "$root/runs/adapter-lib/_retaim_native.so"
ln -sfn "$(realpath "$CARGO_TARGET_DIR/release/lib_match_adapter.so")" "$root/runs/adapter-lib/_match_adapter.so"
