---
id: coherent-draw-platform-bytes
title: Name the operation that makes a coherent draw's bytes depend on the platform
status: ready
depends_on: --
blocks: --
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: research/free-field-synthesis
---

# Name the operation that makes a coherent draw's bytes depend on the platform

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

`bko-direct-2` draws different bytes on Linux on aarch64 and on macOS on arm64 wherever the frame
has a free field, at one commit, one seed and one set of library versions
([B4](../docs/EVIDENCE.md#b4-modern-synthesis-and-prediction-comparators-on-the-diabetes-130-and-synthea-removals),
Result, Platform). `bko-direct`, which has no coherent redraw, draws equal bytes on both, and two
Linux machines draw equal bytes for both arms. So a figure of a coherent arm is tied to the platform
that drew its fill, and some commands must run there
([`docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md#platforms), Platforms). Every arm that redraws its
free fields through
`bko.evaluate.coherent` is open to it. The operation that differs is not known.

## Scope

**In.**

- Draw `bko-direct-2`'s fill of holdout 0 of `b4-cuts-empty` on both platforms at one commit, and
  compare the steps in order: the records before the redraw, each free field's tree, each record's
  leaf and each leaf draw (`bko.evaluate.coherent.coherent_records` and the `conditional_cart` it
  calls). The first step whose output differs is the one to name.
- Whether the `cart` baseline draws equal rows on both platforms at one seed: its trees and leaf
  draw are the ones the coherent redraw calls, and no check compares its rows across platforms. The
  answer replaces the sentence on sequential CART in
  [`docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md#baselines), Reproducibility.
- A command, or a short script in the PR, that shows the two outputs of that step on each platform.
- A recommendation, with its cost: leave the draw as it is, or change it so both platforms agree,
  naming the recorded runs such a change would stop reproducing.

**Out.**

- Any change to an arm's bytes. This unit recommends; a change is a decision of its own, in an ADR.
- The regression's scores, some of which also differ between the platforms, on equal fills.

## Acceptance

- The operation is named, with a command that reproduces the difference on each platform and the
  output each gives.
- The `cart` baseline's rows are compared across the platforms, and the development guide says
  whether they agree.
- The recommendation is written where the decision would be made, in ADR
  [`research/free-field-synthesis`](../docs/adr/research/free-field-synthesis.md).
- `make check` passes.
