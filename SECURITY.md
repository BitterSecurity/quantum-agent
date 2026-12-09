# Security policy

## Supported versions

Quantum Agent, including the Harness library, is pre-1.0. Security fixes land on `main` and ship in the next
release. Only the latest version published on crates.io receives fixes. Upgrade
to it before you report an issue in an older release.

| Version | Supported |
| --- | --- |
| Latest release on crates.io | Yes |
| Earlier releases | No |
| `main` | Yes |

## Reporting a vulnerability

Do not open a public issue, pull request, or discussion for a vulnerability.
Report it privately through GitHub: open the repository's **Security** tab and
choose **Report a vulnerability**, or go to
<https://github.com/BitterSecurity/quantum-agent/security/advisories/new>.

Include:

- the affected crate, version, or commit;
- the impact and the conditions an attacker needs;
- steps or a minimal program that reproduce the issue;
- any fix or mitigation you propose.

The maintainers reply in the private advisory, confirm or decline the report,
and coordinate a fix and a disclosure date with you there. Once a fixed version
is published, they publish the GitHub security advisory and credit you unless
you ask otherwise. For a vulnerability in a published crate, they also request
a [RustSec](https://rustsec.org/) advisory.

## Scope

Report a vulnerability in the published crates or the source on `main`, for
example a request that bypasses the API server's configured authentication,
reads or changes data that authentication should protect, or makes the server
execute code the client should not control. For the Harness crate, an example
is a file tool that escapes the permissions set with
`FilesystemMiddleware::with_permissions`, or a documented result limit that
does not hold. The Harness shell and browser tools run inside the backend or
transport the application supplies. That host enforces command, credential,
and network permissions, as the Harness README describes. Report vulnerabilities in
third-party dependencies to those projects. If a dependency issue affects
Quantum Agent in a way its maintainers cannot fix, report it here as well.
