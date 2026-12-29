#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
binary="$project_dir/target/release/memory-checkpoints"
mode="${1:-}"

case "$mode" in
    smoke|pilot|panel)
        cargo_bin="${CARGO:-cargo}"
        if ! command -v "$cargo_bin" >/dev/null 2>&1 && [[ -x "$HOME/.cargo/bin/cargo" ]]; then
            cargo_bin="$HOME/.cargo/bin/cargo"
        fi
        if command -v "$cargo_bin" >/dev/null 2>&1; then
            "$cargo_bin" build --release --locked --manifest-path "$project_dir/Cargo.toml" --target-dir "$project_dir/target"
        elif [[ ! -x "$binary" ]]; then
            printf '%s\n' 'Install Rust/Cargo or build the project before running this command.' >&2
            exit 1
        else
            for source in "$project_dir/Cargo.toml" "$project_dir/Cargo.lock" "$project_dir"/src/*.rs; do
                if [[ "$source" -nt "$binary" ]]; then
                    printf '%s\n' 'The Rust source is newer than the release binary. Rebuild with Cargo.' >&2
                    exit 1
                fi
            done
        fi
        ;;
esac

exec python3 "$project_dir/run_panel.py" "$@"
