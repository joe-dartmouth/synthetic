# `bko.core`: helpers no stage owns

Hold the code that two or more stages import and that belongs to neither. Today that is the
stamped logging setup: the line format (`FORMAT`), its local-time-with-offset stamp (`Stamp`), the
handler that writes it (`stamped_handler`), and the one `configure` every entry point calls; and
the `versions` line (`bko.core.versions.log_versions`: the commit, whether its tree is dirty, and
the libraries' versions), which `bko.gaps` and `bko.evaluate` both log and
`bko.evaluate.provenance` re-exports; and the child-process primitives (`bko.core.child`). Its
credential-free environment (`child_environment`) is imported by `bko.datasets`' Synthea run,
`bko.ontology`'s ELK run, `bko.evaluate`'s benchmark readings and `bko.baselines`' comparator
arms; its run under a timeout that kills the child's whole process group (`run`) by the
readings; and its long-lived `Session` with a private event stream, `thread_caps` and
`exit_status` by the comparator arms alone. They stay one module because a child's environment,
its process group and the kill of that group at a timeout are one rule: split between `core` and
`baselines`, the readings' and the arms' copies of it could drift (ADR
[`tooling/benchmark-tools-outside-the-lock`](../../../docs/adr/tooling/benchmark-tools-outside-the-lock.md)).

A helper joins only when two or more stages import it and it belongs to neither; a stage's own
public API stays in that stage (ADR
[`tooling/src-layout`](../../../docs/adr/tooling/src-layout.md)). `bko.core` imports no other
`bko` subpackage.

- **Dependencies:** No optional extra.
- **Status:** built.
