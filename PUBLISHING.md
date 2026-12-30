# Publishing checklist

## Prepare the candidate

1. Review the package contents with `cargo package --locked -p texture-compressor --list`.
   Inspect the examples, public text, licences, changelog and release checks.
2. Run the conformance, SIMD identity, decoded alpha and documentation tests.
   State the backend, effort, input type and alpha policy with any performance claims.

Review the README, `llms.txt`, rustdoc, licences and verification records.
Check that the public examples use the right version and Cargo features.
Promote only the unreleased entries included in the candidate. Keep
the scope of each verification claim in the release notes.

## Release by the maintainer

Match the version in `Cargo.toml`, the lockfile and `CHANGELOG.md`.
Use the exact heading `## [X.Y.Z]` with the date on a separate line.
The current release workflow compares the entire heading. A trailing date
on that line would leave its notes empty.

Check the
[CI workflow](.github/workflows/ci.yml) results for the final commit.
CI runs for pushes to `main`, pull requests and manual dispatches.

The [release workflow](.github/workflows/release.yml) is manual. The
maintainer selects the approved tag `vX.Y.Z` as the workflow ref. Pushing
the tag alone does not publish. The workflow checks the tag against
the manifest and extracts the release notes. It performs a dry run,
then publishes the crate using the scoped `CARGO_REGISTRY_TOKEN` repository
secret and creates the GitHub release. Confirm the published archive,
documentation and release notes before announcing the version.
