---
id: evaluate-widening-split
title: Build the reading that splits E22's contrast at the widened records
status: ready
depends_on: --
blocks: evaluate-widening-split-results
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: research/automatic-mapping
---

# Build the reading that splits E22's contrast at the widened records

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

[E22](../docs/EVIDENCE.md#e22-automatic-mappings-on-the-diabetes-130-removal)'s one `above`
branch, `codes-auto-local` minus hand on `bko-direct`'s removed-cell recall at 0.985,
+0.031924 [+0.012023, +0.051826], coincides with widened draws. Its fills widened 5970 draws, 4.8%
of the 125000 rows drawn, against 165 for the hand table's: per arm, draws widened to either
label, to the nearest pattern, and fills with any, from

```
$ awk '$5=="widened"{split($6,a,"=");split($10,e,"=");split($11,n,"=");E[a[2]]+=e[2];N[a[2]]+=n[2];W[a[2]]+=(e[2]+n[2]>0)}END{for(k in E)print k,E[k],N[k],W[k]}' runs/e22-{121..130}/scores.log
bko-direct 2886 3084 100
```

and the same over `runs/e22-{81..90}/scores.log`, `bko-direct 106 59 63`. So the contrast mixes
the automatic table with the widened pool.

Widening is caused by the table: a block holding two concepts that cannot co-occur breaks the
positivity of [RESEARCH.md](../docs/RESEARCH.md#support-deficiency)'s assumption (T), and the
sampler widens there. So widening is a mediator, and the question is how much of the contrast
travels through the widened records. A widening-off control cannot answer it: every
`codes-auto-local` fill widened, so with widening off every attempt would refuse and the run
would stop.

## Scope

**In.**

- Identify each fill's widened records with `DRAW_DIGEST` unchanged, starting from what exists:
  `Draw.fallback`, which merges label-group and widened fields, and `trace`'s re-draw.
- A reading that rescores each `bko-direct` fill with its widened records left out, in both
  families, size-matched: each family drops the automatic fill's widened count, the hand family
  making up the count with seeded random unwidened records. A placebo drops the same count of
  unwidened records.
- The regression and the boosting model.
- A Decision in ADR
  [`research/automatic-mapping`](../docs/adr/research/automatic-mapping.md) for the reading, and
  E22's Configuration naming it.
- `src/bko/generate/direct.py` is at its size cap (`tools/check_file_size.py`), so new code goes
  in its own module.

**Out.**

- A widening-off arm, for the reason above.
- The run itself, which [`evaluate-widening-split-results`](evaluate-widening-split-results.md)
  makes.

## Acceptance

- `DRAW_DIGEST` unchanged.
- A fixture where one record widens is split from one that does not.
- `make check` passes, and the docs match.
