---
id: paper-novelty
title: Define structured support deficiency and audit novelty
status: ready
depends_on: --
blocks: paper-manuscript
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: --
---

# Define structured support deficiency and audit novelty

The set's graph is [direct-index.md](direct-index.md).

## Why this unit exists

A missing subgroup-label cell can admit several target distributions consistent with the observed
data.

It reads
[E19](../docs/EVIDENCE.md#e19-matched-knowledge-controls-on-the-diabetes-130-removal)'s decision: empirical
controls explain `bko-direct`'s removed-cell recall gain over `none`, so conditional sampling and
its limits are carried forward as the paper question. It reads
[P1](../docs/EVIDENCE.md#p1-tableshift-readmission-split)'s TableShift readings and
[E21](../docs/EVIDENCE.md#e21-share-based-quota-sweep-on-the-diabetes-130-removal)'s runs,
so its claim is framed against what those runs show.

## Scope

Define X, Y, G and external K. Exhibit two laws with identical observed training distributions, zero
training mass and positive target mass at (g,y), but different conditional feature laws there. State
what assumptions on transport, dependence and knowledge coverage identify or bound a target
functional. Derive an uncertainty interval or sensitivity bound and give a failure example.

**Findings from planning.**

- Where the definition, the example and the bound are written, a `docs/` document or an ADR, is
  this unit's own first decision.
- The works it must register in [`docs/literature.md`](../docs/literature.md), where
  [`paper-baselines`](paper-baselines.md) has not already registered CuTS or ReTabSyn: CuTS (Vero
  et al. 2024, [PMLR v235 vero24a](https://proceedings.mlr.press/v235/vero24a.html)) and ReTabSyn
  (Lin 2026), each checked from its primary source. It uses the registered entries for AugMask
  (`kim-2026`), Cai et al. on temporal shift (`cai-2025`) and Hasny et al. on missing values
  (`hasny-2026`), and ADR
  [`research/recent-method-applicability`](../docs/adr/research/recent-method-applicability.md)
  for why none runs as an arm. CLLM is
  registered as `seedat-2024`.

## Acceptance

Compare CLLM (Seedat 2024), CuTS (Vero et al. 2024), ReTabSyn (Lin 2026), AugMask (Kim 2026), Cai
et al. on temporal shift (2025) and Hasny et al. on missing values (2026) against the protocol.
Verify each primary source in the literature registry. Distinguish missing cells, scarce rows,
missing values, temporal shift and declarative constraint fine-tuning on observed support. Compare
knowledge source, learned correlations, prediction target, provenance, compute and API use.
Document the search scope and the closest competing claim.
