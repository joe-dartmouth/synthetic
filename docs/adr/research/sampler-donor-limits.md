---
status: accepted
topic: research
created: 2026-11-25
updated: 2026-12-31
---
# Below a donor floor a pick reads the label group's matching records, the cell's included where no reuse cap is set, so a thin cell's few records need not supply every copy, and `bko-capped` also skips a donor at a reuse cap per unit

## Context

`bko-direct` reads each unit of a record, `age`, each field group and each free field, from one
training record: the cell's records that show the drawn pattern, else the label group's (ADR
`research/bkb-direct-generation`). A thin cell's few members then donate many times each. On E6's
thinned cell a fill of 1,250 rows reads every unit it can from the 19 records the removal keeps,
so the added rows repeat those records' values, which `privacy`'s field-group match attack and donor
reuse read (ADR `research/membership-inference-reading`).

Hot-deck imputation meets the same shape: a sparse pool over-uses a single donor. Andridge and
Little report that some hot decks therefore limit the number of times any donor is used, and that
the limit trades a gain in precision against bias from poorer matches
([`andridge-2010`](../../literature.md#missing-data-and-imputation)); their concern is variance,
and this record borrows the mechanism for exposure. k-anonymity asks that each released record be
indistinguishable from at least k-1 others on its quasi-identifiers
([`sweeney-2002`](../../literature.md#privacy)); that work is not fetched, so the statement is
this record's, and nothing here claims k-anonymity.

The fused shares that decide which concepts a record shows are noised by the label group's prior,
but the values are copied. A noised share bounds nothing about a value once that value is copied
whole, so a limit on exposure has to act on who donates.

## Decision Drivers

* **Must bound how often one record donates one unit's values in a fill**, so a thin cell's
  members stop donating every row.
* **Must never copy from the cell, under a cap, a pattern that fewer cell records show than a
  floor**, so a singleton pattern is not copied from its one holder.
* **Must not, in a floored draw with no cap, copy from fewer donors than the cell holds or refuse a
  pick the unlimited draw makes**, since `bko-draw` fills every flagged cell of a frame.
* **Must leave `bko-direct`'s draw byte for byte**, so its runs re-read under identity checks.
* **Must still fill E6's cell**, whose label group holds far fewer records than a fill makes
  picks.

## Decision

1. **Spec fields.** `DrawSpec.min_donors`, an int at least 1, default 1, and
   `DrawSpec.reuse_cap`, an int at least 1 or None, default None. `reuse_cap` off its default needs
   `mapped=True` and `presence` shares. `min_donors` off its default is taken at `mapped=False` and
   at `presence` logic too, and refused at `presence` pooled and with `donors=False`, where no donor
   is picked by pattern. Each is logged only off its default, as every spec field is.
   `microaggregate` beside a `min_donors` above 1 with no `reuse_cap` is refused, since an averaged
   unit does not read the pool of Decision 8 (ADR `research/microaggregated-donors`).
2. **Arms.** `bko-capped` draws at `min_donors=2` and `reuse_cap=1`. `bko-draw` and each core
   ablation that carries its floor draw at `min_donors=20` with no cap (ADR
   `research/bkb-direct-generation`, Decision 14).
3. **Floor under a cap.** Under a `reuse_cap`, a unit whose cell holds fewer records showing the
   drawn pattern than `min_donors` reads the label group's matching records less the cell's own
   records, so a pattern below the floor is never copied from the cell. For `age` the label group
   is its records in the cell's age band, as for `bko-direct`, with or without a cap.
4. **Cap.** Within one fill attempt, a donor that has given a unit's values `reuse_cap` times is
   skipped for that unit. The count is kept per (unit, donor): one record may still give each
   unit once, so a record's total donations can reach `reuse_cap` times the frame's unit count,
   which `donor-max` reads. The count spans every cell of one `sample` call, which is one fill
   attempt, and the next call starts it at 0.
5. **Exhaustion under a cap.** When the floor holds and every matching cell donor is at the cap,
   the pick reads the label group's matching records less those at the cap. When the floor fails,
   the pool of Decision 3 less those at the cap is the only pool. When the pool a pick reaches is
   empty, the draw raises `SamplingError`, and the harness retries the fill at a derived seed, as
   it retries any refused attempt.
6. **Pick.** One uniform draw from the pool per unit, as `bko-direct`'s pick, so `bko-capped`
   differs from `bko-direct` only in which records the pool holds.
7. **Relation to E10's PRAM arms.** `bko-direct-pram` redraws unmapped values after the draw (ADR
   `research/identifier-perturbation`); `bko-capped` changes who donates and leaves each copied
   value as its donor held it. The two act at different steps and can be read against the same
   reference arm, `bko-direct`.
8. **Floor with no cap.** A unit whose cell holds fewer records showing the drawn pattern than
   `min_donors` reads the label group's matching records, the cell's among them, as one pool. This
   rests on each label-group pool holding each of the cell's records once; the pick does not check
   it. A pick at or above the floor, or with no matching cell record, is made as the unlimited draw
   makes it. So the floor refuses no pick that draw makes. The floor counts the cell's matching
   records, not the pool's, and the pool itself may hold fewer than the floor. The arms that redraw
   free fields after the draw apply the floor to that redraw too (ADR
   `research/free-field-synthesis`, Decision 7). `bko-capped` and `bko-micro` set a cap and follow
   Decisions 3 and 5.
9. **Log.** With either limit set, the sampler writes one `limits` line per cell, counting
   `floor_redirects` and `cap_skips`. A floor with no cap ends the line with `cell_picks=`, the
   redirected picks that chose a record of the cell. A redirected pick is logged as a fallback only
   where its record is outside the cell.
10. **Standing.** `bko-capped` is an ablation arm outside `bko-direct-2`. At its one registered
   value its fill of E6's thinned cell refuses at every attempt on some holdouts of E14's runs,
   which meets this record's reversal condition; E14's Result in `docs/EVIDENCE.md` names the
   holdouts, and its Runs hold each refusal's log lines.

## Rationale

A cap per (unit, donor) is the one form that both bounds reuse and fills E6's cell. Each row
makes one pick per unit, so a cap of 1 on a record's total donations would need a donor per pick,
the fill's rows times the frame's units, against the 3,749 records of the cell's label group
(`runs/e9-2/scores.log`); a cap per unit asks only that a unit's pool hold as many records as the
fill has rows, which the cell's label group does.
`bko-draw`'s floor of 20 and its reasons are ADR `research/bkb-direct-generation`'s, Decision 14
and Rationale.

A floor with no cap reads one pool of the cell and its label group, not the label group less the
cell, because the exclusion can leave fewer donors than the cell holds: with 19 records of the cell
and 1 outside it showing a pattern, every pick copies the one outside. The pool of Decision 8 never
holds fewer donors than the cell or than the label group's other records, and it needs no fallback.

A floor of 2 is the smallest that keeps a singleton pattern out of the cell. A cap of 1 is the
tightest a uniform pick can meet. Raising at exhaustion keeps the cap a bound: a fallback to the
least-used donor would let the cap break silently. The retry at a derived seed is the harness's
existing path for a refused attempt, so the arm needs no new control flow.

## Consequences

**Gained**: a free, seeded arm whose contrast with `bko-direct` on the same holdouts reads what a
donor floor and a reuse cap do to the match attack and to donor reuse, at the cost the variant
rule reads on removed-cell recall.
**Accepted**: no differential-privacy claim; a singleton pattern of the cell can still be copied
from a record of the label group that shows it, and under a floor with no cap from its one holder in
the cell, one record of the pool; a floor with no cap bounds no donor's reuse; a record can donate
once per unit, so `donor-max` may exceed the cap; a pool exhausted on every attempt refuses the
fill.

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| A cap on a record's total donations | Cannot fill E6's cell: each row makes one pick per unit, so a fill needs more donor slots than the label group holds | 2026-11-25 |
| A least-used fallback at exhaustion | Gives no bound: the cap breaks whenever the pool runs out | 2026-11-25 |
| Distance-based rejection of a drawn row | Out of the unit's scope; it bounds similarity after the draw, not who donates | 2026-11-25 |
| A differential-privacy claim | Values are copied from records, and no mechanism here adds calibrated noise to them | 2026-11-25 |
| `bko-capped`'s floor of 2 and cap of 1 as a `bko-direct-2` variant | Its fill of E6's thinned cell refuses at every attempt on holdouts 49 and 88, so the variant inclusion rule reads no target (E14) | 2026-12-03 |
| `min_donors` refused without the mapping table and at presence logic | `bko-draw-nomap` and `bko-draw-logic` carry `bko-draw`'s floor, so that each removes only its own part; the refusal leaves no such ablation | 2026-12-30 |
| A floor with no cap that reads the label group less the cell's records, and the cell's where that leaves none | Copying can concentrate on fewer donors than the cell holds: with 19 cell donors and 1 outside, every pick copies the one outside | 2026-12-30 |

## Enforcement

- Owner: `src/bko/generate/donors.py` with the spec in `src/bko/generate/draw_spec.py`,
  `src/bko/generate/direct.py`, `src/bko/evaluate/direct_arms.py`,
  `src/bko/evaluate/runs_direct.py`
- Pinned by: `tests/test_generate_direct.py` (`DRAW_DIGEST`, `bko-direct`'s draw unchanged),
  `tests/test_evaluate_draw_floor.py` (the floor with no cap: the pool of Decision 8 and its
  premise, a tree pick among the units, the `limits` line, the floored arms' thinned-cell digests
  and the capped arms' refusals), `tests/test_generate_micro.py` (the refusal of an averaged spec),
  `tests/test_generate_capped.py` (`CAPPED_DIGEST`, `bko-capped`'s draw unchanged; the spec's
  refusals and logging, the cap per unit, the floor, the barred cell donors, exhaustion and
  determinism), `tests/test_evaluate_capped.py` (the arm's params, its trace and the refusal of a
  float cap, donor reuse per unit, E14's runs and their reference arm),
  `tests/test_generate_capped_pinned.py` (a fill of E6's cell completes at both fractions on the
  pinned data, run with `--releases`)

## Reversal Conditions

**The match attack's AUC of `bko-capped` does not fall below `bko-direct`'s** on E14's runs; the
check is E14's Result in `docs/EVIDENCE.md`. **A fill of E6's cell raises at every attempt**; the
check is E14's `scores.log`. **The floor with no cap costs recall**: E25's `bko-draw` minus
`bko-draw-nofloor` on `recall-hgb` (scope `flagged-subgroups`, source `augmented`, `paired`'s
unadjusted 0.95 interval) lies wholly below 0 on any of the rescored thinned runs `e25-groups-thin`,
`e25-thin`, `e25-synthea` or `e25-supported-thin`; the check is E25's Result. The contrast switches
off the picks' floor and the redraw floor together.

## Related

- [Direct generation draws each mapped concept at its fused share and reads fields from matching records](bkb-direct-generation.md)
- [Membership inference, verbatim matches and NNDR read an arm's added rows against a null arm, outside the removed cell](membership-inference-reading.md)
- [`bko-micro` averages each numeric field but `age` over three donors of one key class, on `bko-capped`'s floor and cap](microaggregated-donors.md)
- [A perturbation arm rewrites the 19 unmapped Diabetes fields through the Messages API, beside a free PRAM arm, with per-call value quotas and a per-holdout reading of how far each moves the label-1 shapes](identifier-perturbation.md)
