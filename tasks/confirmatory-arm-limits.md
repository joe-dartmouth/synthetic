---
id: confirmatory-arm-limits
title: Let the arms that refuse a confirmatory frame run on it
status: ready
depends_on: --
blocks: --
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: research/modern-comparators, research/logic-only-ablation, research/matched-knowledge-controls
---

# Let the arms that refuse a confirmatory frame run on it

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

Four arms cannot run on one confirmatory frame each.
[`evaluate-confirmatory-registration`](evaluate-confirmatory-registration.md) records each as not
runnable with its reason and waits for none of these changes. Each reason was found by reading the
code and counting training rows, with no fit.

## Scope

**In.**

- `bko-logic` on `acs`: a component of 13 concepts passes `bko.generate.logic.MAX_COMPONENT`. Every
  arm that draws presence from logic shares it, `bko-draw-logic` among them.
- `hb-marginals` on `acs`: `OCCP` alone implies more free parameters than
  `bko.baselines.multilevel_fit.MAX_PARAMETERS`.
- `tabsyn` on `nhamcs`: `bench/tabsyn/fit.py` needs a selection split that leaves every code in the
  training rows, and the five diagnosis fields hold codes that one record alone carries.
- `cuts` on `acs`: every `is_a` pair joins two codes of the single-valued `OCCP`, so each
  implication would forbid the narrow occupation. The program would state only pairs one record can
  hold, computed per frame at fit time, since these frames are built from their records.
- For each, the change, with its named `RUNS` entry and `docs/EVIDENCE.md` Configuration at
  `not yet run`, or a recorded decision to leave it. A results unit of its own runs what this unit
  registers.

**Out.**

- Adding an arm to a confirmatory run after its tag. A changed arm is a new named run.

## Acceptance

- Each of the four is changed under test or its ADR records why it stays.
- The digest tests of the changed arms' existing draws pass unchanged.
- A `tabsyn` change passes `make tabsyn-test` and a `cuts` change `make cuts-test` on a CUDA host,
  since the gate runs neither tool.
- `make check` passes.
