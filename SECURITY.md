# Security policy

## Supported versions

Security fixes go into the latest release of `kanok`, `kanok-core`, and `kanok-gpu`. All three
packages share one version number. Before you report a problem, please upgrade to the latest
release and check that it is still there.

## Reporting a vulnerability

Please don't open a public issue. Report privately instead, through
[GitHub's private vulnerability reporting](https://github.com/kfuangsung/kanok/security/advisories/new):
on the repository's **Security** tab, click **Report a vulnerability**.

Include the affected version, a description of the problem, and a way to reproduce it. kanok is
maintained by one person, so replies come on a best-effort basis. You should hear back within a few
days. Once a fix is released, the issue will be disclosed in a GitHub security advisory that credits
you, unless you'd rather not be named.

## Scope

Examples of what counts as a vulnerability:

- memory unsafety (a crash, out-of-bounds read or write, or undefined behavior) that safe Rust or
  Python input can trigger, for example in the `unsafe` blocks of the histogram, prediction, or
  vector-search code;
- a problem in how releases are built or published.

Releases are built and published by GitHub Actions (`.github/workflows/release.yml`) using trusted
publishing, so no long-lived PyPI or crates.io tokens exist.

Wrong results, slow fits, and running out of memory on very large inputs are bugs, not
vulnerabilities. Please report them as regular issues.
