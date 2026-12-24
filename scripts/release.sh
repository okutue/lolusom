#!/usr/bin/env bash
# Builds an install file to give to others, into dist/.
#
#     bash scripts/release.sh windows      on Windows, in Git Bash
#     bash scripts/release.sh linux        on Windows or Linux, with ziglang from PyPI, for older systems too
#
# Needs maturin and python on the PATH, or in MATURIN and PYTHON. More arguments go to maturin.
set -euo pipefail
cd "$(dirname "$0")/.."

system="${1:?windows or linux}"
shift
case "$system" in
windows)
    target=x86_64-pc-windows-msvc
    # What the licences are collected for, and what is built, must be the same.
    features=()
    options=()
    ;;
linux)
    target=x86_64-unknown-linux-gnu
    # Without SQL queries, which would need unixODBC on every machine.
    features=(--no-default-features --features pyo3/extension-module)
    options=(--zig --compatibility manylinux_2_28)
    ;;
*)
    echo "windows or linux, not $system" >&2
    exit 2
    ;;
esac

native() { if command -v cygpath >/dev/null; then cygpath -w "$1"; else echo "$1"; fi; }
home="$(native "$HOME")"
root="$(native "$PWD")"

# Without this, the file has the paths of this computer in it, and so the name of its user.
export CARGO_ENCODED_RUSTFLAGS="--remap-path-prefix=$home=/build"$'\x1f'"--remap-path-prefix=$root=/lolusom"
if [ "$system" = windows ]; then
    export CFLAGS="/d1trimfile:$home\\"
else
    export CFLAGS="-ffile-prefix-map=$home=/build"
fi

# maturin takes only licences that are next to pyproject.toml.
package=crates/python
trap 'rm -f $package/LICENSE-APACHE $package/LICENSE-MIT $package/THIRD-PARTY-LICENCES.txt' EXIT
cp LICENSE-APACHE LICENSE-MIT "$package/"
"${PYTHON:-python}" scripts/licences.py "$package/THIRD-PARTY-LICENCES.txt" "$target" "${features[@]}"

(cd "$package" && "${MATURIN:-maturin}" build --release --locked --target "$target" "${features[@]}" "${options[@]}" \
    -o ../../dist "$@")
"${PYTHON:-python}" scripts/check_wheel.py "$system" "$(basename "$HOME")"
