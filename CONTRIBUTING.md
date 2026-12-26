# Contributing

Keep changes focused. In the pull request, describe the behavior you changed
and the tests you ran. Update the relevant documentation for changes to public
APIs or numerical limits.

## Development

Install the core and development tools with `python -m pip install -e '.[dev]'`.
Install the integrations needed for your change. CI also tests the
`.[all,dev]` installation. Run the relevant tests, `ruff check .`, and
`ruff format --check .`. For packaging changes, build with `python -m build`
and check the distributions with `python -m twine check dist/*`.

Install Rust 1.85 or later to build the Rust kernels from source. Run
`cargo test --locked --offline --manifest-path rust/Cargo.toml` for kernel
tests. Set `OPENQML_REQUIRE_RUST=1` when installing from source to require
the compiled kernels. Published wheels include them.

Add a focused regression test for a corrected numerical, execution or API
contract. The installed package contains runtime modules and typing metadata.
For performance measurements, report the workload, precision, device, and
which operations the timing includes.

## Compatibility and release

Preserve supported Python/framework versions and documented public imports.
Validate public inputs before backend dispatch or large allocations. Raise
the appropriate OpenQML exception for invalid inputs. Preserve autodiff
and device placement.

Releases use the existing test/build workflow and PyPI trusted publishing.
The version in `pyproject.toml` and `openqml.__version__` must agree. Maintainers
verify the installed distribution against the merged source. See the
[security policy](SECURITY.md) for reporting instructions and
[governance](GOVERNANCE.md) for project decisions.
