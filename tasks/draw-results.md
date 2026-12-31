---
id: draw-results
title: Run bko-draw and its core ablations and name the confirmatory candidate
status: ready
depends_on: --
blocks: evaluate-confirmatory-registration
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: research/bko-direct-candidate
---

# Run bko-draw and its core ablations and name the confirmatory candidate

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

The registration fixes its candidate, and the draw `bko-draw` adds is read on no development
frame before this run.

## Scope

**In.**

- The runs of
  [E24](../docs/EVIDENCE.md#e24-reduced-hierarchy-draw-on-the-diabetes-130-and-uci-removals) and of
  [E25](../docs/EVIDENCE.md#e25-core-ablations-of-bko-draw-on-the-diabetes-130-and-synthea-removals),
  with the `rows`, `panel`, `truth`, `privacy`, `representativeness` and `contradictions --rows` the
  queue plans for them. Each reading takes a 1.0 run from its recorded folders, `e24-groups-empty`,
  `e24-auto-empty`, `e25-groups-empty`, `e25-empty` and `e25-supported-empty`, and every other run,
  `e24-uci` among them, from the folders scored at the donor floor's code (E24's and E25's
  Configurations). A 1.0 run is taken from its recorded folder on the premise that each of its gap
  `quota-rule` lines asks the emptied cell alone with `count=0`, and the redraw at tag
  `run/floor-check-4` found every floored arm's fill of those runs equal to its recorded sha256
  (`e24-110`, `e25-193`); E24's Configuration holds the count and its command. `e24-uci` asks a
  small cell too, so it is rescored. `trace` and `privacy` refuse a folder whose `arm` line names
  another spec than the arm's, so a recorded folder is read with the code of its own
  `versions commit=` line. The queues and the two steps of the candidate rule run in this order:
  1. `mac-e24`: `e24-groups-thin`, `e24-groups-empty` and `e24-uci`;
  2. step 1: the rule's conditions 1 and 2, the four `diabetes-groups` intervals. One that is not
     wholly above -0.0480 stops the unit;
  3. `mac-e25`: the seven E25 runs, started only with step 1 met;
  4. `mac-e24-auto`: `e24-auto-thin` and `e24-auto-empty`;
  5. `mac-floor`: `e24-groups-thin`, `e24-uci`, `e25-groups-thin`, `e25-thin`, `e25-synthea` and
     `e25-supported-thin` at the floor's code;
  6. `mac-floor-auto`: `e24-auto-thin` at the floor's code;
  7. step 2: condition 3, the two `diabetes-codes-auto-local` intervals, the thin one from
     `mac-floor-auto`'s folders, and conditions 1 and 2 read again with their thin intervals from
     `mac-floor`'s.

  Each interval must also read `undefined=0`, at step 1 and at step 2. Before a step is read, each
  deciding run's `scores.log` is checked to flag the removed cell alone, and E24 cites, per run, the
  `flagged` log lines that show it. A deciding run that flags another cell leaves its step not met.
  Both steps met names `bko-draw` the confirmatory candidate.
- The stop path, where step 1 or step 2 is not met. E24 is `complete`, with the intervals read and
  the outcome that the user decides. E25 keeps the status its runs reached. No ADR and no RESEARCH
  text names a candidate.
- The resume rule. A failed job is resumed with the identical command only for a cause outside the
  code. A resume deletes the job's stage (`src/bko/evaluate/queue_runner.py:170-181`), so before any
  resume the queue runner's log is kept and the failed job's stage logs are copied out. The entry
  lists each stop, its cause and each resume, and cites the runner log by sha256.
- The share reading, from the slices' `rows` stores.
  [E24](../docs/EVIDENCE.md#e24-reduced-hierarchy-draw-on-the-diabetes-130-and-uci-removals)'s
  Configuration defines it and registers it for E24's runs, and E25's registers it for E25's. Its
  script is untracked, and each entry cites it and the output for its own runs by sha256.
- `e24-uci`'s readings, which decide nothing: `bko-draw` minus `bko-direct` over its three flagged
  cells, a pooled-scope reading reported apart from the six deciding intervals, and the share
  reading's own items for that run.
- The integrity check that
  [E25](../docs/EVIDENCE.md#e25-core-ablations-of-bko-draw-on-the-diabetes-130-and-synthea-removals)'s
  Configuration registers, before any other E25 reading. That Configuration holds what is compared
  and what a difference stops. `bko-draw-base` equals `bko-direct` everywhere; `bko-draw-nohier`
  equals `bko-coherent` at 1.0 alone, since it carries the floor.
- E25's `bko-draw` minus `bko-draw-nofloor` on `e25-groups-thin`, `e25-thin`, `e25-synthea` and
  `e25-supported-thin`, inside each run's Holm family (on `e25-supported-thin`, a family of 2 with
  the `bko-draw-kb` contrast) and under boosting.
- The other readings of E25's Configuration, with `truth`, `panel`, `privacy`, `representativeness`
  and `contradictions --rows` recorded as the queue wrote them.
- The pairing with the comparators' runs, for each run whose `docs/EVIDENCE.md` entry holds a Runs
  row at the `origin/main` commit the pairing starts from, which E25 records:
  - where the run's scores are on the Mac, each `bko-draw` fill's sha256 in the matching `e25` run
    is compared with that run's own `bko-direct-2` `arm` line. They are expected equal only on an
    emptied cell's fill where that run's `hier` line reads `clamped=0`, and the count that differ is
    recorded. A tool's contrast with `bko-direct-2` stands for its contrast with `bko-draw` only
    where every fill is of that kind; on a thinned cell the floor makes the two arms differ;
  - then `paired --against-run` of `bko-draw` and the core arms from the `e25` run, a thinned one
    from the floor's folders. Holdouts pair only where both runs score `none` alike, and `paired`
    drops one that does not match with a warning alone, so a reading whose log does not show
    `excluded=0` with every shared holdout paired is recorded as failed, with no figure;
  - no comparator is fitted again. `bko-draw-base` draws the bytes of those runs' `bko-direct`. The
    core arms get no TabPFN score: `EXTRA` of `bko.evaluate.panel`, which names the run families
    TabPFN scores, names no E25 run;
  - a run whose scores are not on the Mac is recorded as not paired for that reason. A run recorded
    later is paired by the unit that cites it.
- E24's and E25's Runs, Result and Read against. E24's Result holds the six deciding intervals and
  the rule's outcome. ADR
  [`research/bko-direct-candidate`](../docs/adr/research/bko-direct-candidate.md) and RESEARCH
  section 11 name the arm the rule picks.
- `cleanup:tests/figure-check-skips-p-holm` of [`CLEANUP.md`](CLEANUP.md) is paid, since the two
  Results print `p_holm`: the figures check compares each printed `p_holm` with its `paired.csv`,
  for every group it registers, E24's and E25's included.

**Out.**

- A change to an arm after its scores are read, which is a new arm. `bko-draw` and its ablations
  follow [`direct-index.md`](direct-index.md)'s rule instead
  ([RESEARCH, Disclosure](../docs/RESEARCH.md#disclosure)).

## Acceptance

- Both entries are `complete`, and the candidate ADR names the confirmatory candidate.
- On the stop path, E24 is `complete` with the outcome that the user decides, and these items do not
  apply: E25 `complete`, the candidate named in the ADR, and each reading of a run that did not
  start.
- E24 cites, per deciding run, the `flagged` lines that show the removed cell alone, and each entry
  lists its stops, causes and resumes with the runner log's sha256.
- E24 holds the six intervals, the drawn against fused shares, the capped concepts' reading and
  `e24-uci`'s readings.
- On `diabetes-groups` at both fractions, the count of `pairs` lines with `arm=bko-draw` and
  `several` above 0 at the removed cell equals the holdout count. Without it the candidate rule says
  nothing of the added draw.
- E25 holds the integrity check's result and its runs' share reading, and each comparator run with a
  Runs row at the recorded commit is paired, failed or not paired, with its reason.
- A test shows that a wrong printed `p_holm` fails the figures check and a right one passes, and the
  CLEANUP entry and every citation of its key are deleted.
- The `--evidence` tests show no failure that is absent at `origin/main`.
- `make check` passes.
