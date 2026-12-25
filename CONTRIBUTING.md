# Contributing

Thanks for your interest. Issues and pull requests are welcome.

## Build

Command line:

```sh
cargo build --release
cargo run -- --help
```

Works on Windows and Linux, and on macOS, which is only tested on GitHub. On Linux, install a C compiler first, and for
SQL queries unixODBC with its developer files (`unixodbc-dev` on Ubuntu). To do without SQL queries, and so without unixODBC, add
`--no-default-features` to the `cargo` commands, and `--no-default-features --features pyo3/extension-module` to
`maturin`.

Python package, into a virtual environment (needs [maturin](https://www.maturin.rs/)):

```sh
python -m venv .venv
.venv/Scripts/activate          # Windows; on macOS and Linux: source .venv/bin/activate
pip install maturin pytest pyarrow polars pandas deltalake "moto[server]" boto3 numpy duckdb ipykernel
cd crates/python && maturin develop && cd ../..
pytest crates/python/tests
```

The install files to give to others are made by `scripts/release.sh`. It leaves the paths of your computer out of them,
which the plain commands do not, and adds the licences of everything they contain.

## Before you open a pull request

```sh
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

- Test with generated or public data only.
- Add a line to `CHANGELOG.md` under "Unreleased" for user-visible changes.

## Licence

By contributing, you agree that your work is dual licensed under MIT and Apache-2.0, as described in the README.
