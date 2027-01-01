# synthetic: Bayesian Knowledge-Driven Ontologies for Synthetic Data

ENGG 119 team project (Partiban Anathurai, Shirley Asangi, Joe Laws, Krish Sapru). It tests whether
medical knowledge, held as a Bayesian Knowledge-driven Ontology (BKO), can find coverage gaps in a
clinical tabular dataset and guide synthetic-record generation that fills them, improving
heart-disease prediction for underrepresented groups. The Python package is `bko`.

> Status: every pipeline stage is built, and the gate runs; each `src/bko/` subpackage's README
> says what its stage holds. The plan of record is [`docs/RESEARCH.md`](docs/RESEARCH.md),
> converted from the team's proposal 2-pager; the research brief is background, and where the two
> disagree the 2-pager governs (RESEARCH section 9). Both stay outside the repository.


This file is the single home for agent guidance in this repository. `CLAUDE.md` and `GEMINI.md`
import it (ADR `tooling/agent-config-single-home`).

## Commands

- `make setup`: install the `dev`, `data`, `synth`, `eval`, `ontology`, `llm`, `app` and `slm`
  extras from `uv.lock`.
- `make check`: the whole gate. There is no CI and there are no git hooks, so a person runs it
  before opening a PR.
- `make format`: apply formatting.
- `make cells`: fetch UCI Heart Disease into `data/` and print its cell counts
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#data)).
- `make synthea`: generate the pinned Synthea population and print the default ablation's cell
  counts (needs a JDK).
- `make reproduce`: rebuild Santos et al.'s MONDO/DO fusion example from the pinned releases and
  compare each quantity with the paper
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#fusion-reproduction)).
- `make app`: serve the Streamlit app over UCI Heart Disease on `127.0.0.1`. A live BKO fill
  spends money and needs an Anthropic credential ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#app)).
- `make video-env`, then `make video`: build ManimGL's own environment outside the lock, then render
  the demo video into `video/media/`. It needs FFmpeg and makes no API call
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#video)).
- `make syntheval-env`, then `make syntheval-test`: build SynthEval's own environment outside the
  lock, then run its scoring script's real test on a tiny fixture fill. On macOS it needs
  `brew install libomp`
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#benchmark-environments)).
- `make sdnist-env`, then `make sdnist-test`: build SDNist 2.3.0's own Python 3.11 environment
  outside the lock, then run its scoring script's real test on the CRC bundle's Massachusetts
  excerpt, already in `data/`
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#benchmark-environments)).
- `make arf-env`, then `make arf-test`; `make forest-diffusion-env`, then
  `make forest-diffusion-test`: build each comparator arm's own Python 3.12 environment outside
  the lock, ARF's with `arfpy` cloned at its pinned commit, then run a real fit of its `fit.py` on
  a small common split ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#benchmark-environments)).
- `make tabsyn-env`, then `make tabsyn-test`; `make cuts-env`, then `make cuts-test`;
  `make tabpfn-env`, then `make tabpfn-test`: build TabSyn's, CuTS's and TabPFN's own Python 3.12
  environments outside the lock, TabSyn and CuTS cloned at their pinned commits, then run a real
  fit, epochs cut, or TabPFN's scoring of the common split, on a CUDA host; `tabpfn-test` fetches
  the 876 MB pinned weights into `data/` if absent
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#benchmark-environments)).
- `make great-env`, then `make great-test`; `make realtabformer-env`, then
  `make realtabformer-test`: build GReaT's and REaLTabFormer's own Python 3.12 environments
  outside the lock, then run a real fit, epochs cut, on a CUDA host; `great-test` fetches GPT-2
  medium's pinned files into `data/` if absent
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#benchmark-environments)).
- `uv run --no-sync python -m bko.baselines <method> [--rows N]`: build one comparison method's
  training set from the UCI training split and print it as CSV
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#baselines)).
- `uv run --no-sync python -m bko.evaluate score [--in-flight N] [--distance-threads N] [--parallel-attempts N] --log runs/<run-id>/calls.jsonl --candidates runs/<run-id>/holdout-candidates.jsonl --fills runs/<run-id>/fills.jsonl > runs/<run-id>/scores.csv`,
  then `uv run --no-sync python -m bko.evaluate compare runs/<run-id>/scores.csv`: score every E1 arm
  on E1's holdouts, keeping every candidate a BKO arm generates per holdout and every fill a kept
  arm draws in `fills.jsonl`, then judge `bko`
  against E1's criteria. A run with a bench arm also takes `--fits runs/<run-id>/fits.jsonl`,
  one line per comparator fit. `score` spends money through its Messages arms and needs an Anthropic
  credential
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#evaluation) holds the guarded command and says what
  `--candidate` judges); `score --replay` rereads a paid run's call log for free, and
  `score --rehearse` runs every BKO call on canned replies for free. Each takes an optional run
  name first (default `e1`).
- `test ! -e runs/<run-id>/scores.csv && test ! -e runs/<run-id>/merge.log && uv run --no-sync python -m bko.evaluate merge <run> <scores>... > runs/<run-id>/scores.csv 2> runs/<run-id>/merge.log </dev/null`:
  join holdout slices' scores, such as `e3-a`'s and `e3-b`'s for `e3`, into the bytes one run of
  `<run>` writes, refusing overlapping or missing holdouts and slices of other code or
  configuration; `compare <run>` reads the result. It
  makes no API call ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#evaluation)).
- `mkdir -p runs/<run-id>-shared && test ! -e runs/<run-id>-shared/scores.csv && test ! -e runs/<run-id>-shared/scores.log && uv run --no-sync python -m bko.evaluate shared <run> --folder runs/<run-id> [--with runs/<base-id>]... [--distance-threads N] > runs/<run-id>-shared/scores.csv 2> runs/<run-id>-shared/scores.log`:
  rescore a run's folder from its own files on the test split that no arm of it or of a `--with`
  folder copies, so `compare --beside` pairs the holdouts a copy would exclude. It makes no API
  call ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#evaluation) holds the guarded commands).
- `mkdir runs/<run-id>-rows && test ! -e runs/<run-id>-rows/scores.csv && env VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 uv run --no-sync python -m bko.evaluate rows <run> --folder runs/<run-id> --rows runs/<run-id>-rows/rows.jsonl [--distance-threads N] > runs/<run-id>-rows/scores.csv 2> runs/<run-id>-rows/scores.log`:
  rescore a run's folder at its own models through the identity checks and the strict check 7, and
  store every fill in a sha-verified `rows.jsonl`, reading a kept fill from the folder's
  `fills.jsonl` in place of fitting again. It makes no API call
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#evaluation) holds the guarded command).
- `mkdir runs/<run-id>-panel && test ! -e runs/<run-id>-panel/scores.csv && env VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 uv run --no-sync python -m bko.evaluate panel <run> --folder runs/<run-id> --rows runs/<run-id>-rows/rows.jsonl [--distance-threads N] [--forest-threads N] [--reuse runs/<source-id>-panel --reuse-rows runs/<source-id>-rows/rows.jsonl --reused runs/<run-id>-panel/reused.csv [--runs-dir DIR]] > runs/<run-id>-panel/scores.csv 2> runs/<run-id>-panel/scores.log </dev/null`:
  score a run's stored fills under the classifier panel, a random forest, extra trees, a
  multilayer perceptron and naive Bayes beside the regression and the boosting model, with their
  calibration and no verdict, after `rows` has written the store. A run `panel.EXTRA` names
  also scores `tabpfn` on CUDA and requires `--fits runs/<run-id>-panel/fits.jsonl`. The `--reuse`
  group copies an arm's rows from an earlier `panel` reading whose every input is equal. It makes no
  API call ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#evaluation) holds the guarded commands).
- `mkdir -p runs/<run-id> && test ! -e runs/<run-id>/privacy.csv && env VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 uv run --no-sync python -m bko.evaluate privacy <run> [--runs-dir DIR] $(printf -- '--rows %s ' runs/<store-id>-rows/rows.jsonl <more>...) [--distance-threads N] [--processes N] > runs/<run-id>/privacy.csv 2> runs/<run-id>/privacy.log </dev/null`:
  read a run's stored fills for membership inference and NNDR beside distance to closest record,
  each arm's contrast against the run family's reference arm, set in `REFERENCE` of
  `bko.evaluate.reference`, per scope, with a field-group match attack and each direct fill's donor
  reuse, read from a re-draw of the fill. `--rows` repeats,
  once per slice's store. It makes no API call
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#evaluation) holds the guarded command).
- `mkdir -p runs/<run-id> && test ! -e runs/<run-id>/truth.csv && test ! -e runs/<run-id>/truth.log && env VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 uv run --no-sync python -m bko.evaluate truth <run> [--runs-dir DIR] $(printf -- '--rows %s ' runs/<store-id>-rows/rows.jsonl <more>...) > runs/<run-id>/truth.csv 2> runs/<run-id>/truth.log </dev/null`:
  read each arm's gap fill rows in a run's removed cell against the records the removal took,
  re-derived per holdout, with the fidelity measures a replica is scored by, leaving `real` out
  and refusing a run with no removal. `--rows` repeats, once per slice's store. It makes no API
  call ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#evaluation) holds the guarded command).
- `mkdir -p runs/<run-id> && test ! -e runs/<run-id>/representativeness.csv && test ! -e runs/<run-id>/representativeness.log && uv run --no-sync python -m bko.evaluate representativeness <run> [--runs-dir DIR] $(printf -- '--rows %s ' runs/<store-id>-rows/rows.jsonl <more>...) > runs/<run-id>/representativeness.csv 2> runs/<run-id>/representativeness.log </dev/null`:
  read each arm's gap fill rows in each flagged cell of a run against the cell's fused concept
  shares, with the cell's share of the arm's training set beside `real`'s and the arm's flagged
  recall, refusing a run without `real`. `--rows` repeats, once per slice's store. It makes no
  API call ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#evaluation) holds the guarded command).
- `mkdir -p runs/<run-id>-syntheval && test ! -e runs/<run-id>-syntheval/syntheval.csv && test ! -e runs/<run-id>-syntheval/syntheval.log && uv run --no-sync python -m bko.evaluate syntheval <run> --folder runs/<run-id> --rows runs/<run-id>-rows/rows.jsonl > runs/<run-id>-syntheval/syntheval.csv 2> runs/<run-id>-syntheval/syntheval.log </dev/null`:
  score each replica fill of a run's `rows` store under SynthEval's metrics in the environment
  `make syntheval-env` builds outside the lock. It makes no API call
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#evaluation) holds the paragraph).
- `mkdir -p runs/<run-id>-sdnist && test ! -e runs/<run-id>-sdnist/sdnist.csv && test ! -e runs/<run-id>-sdnist/sdnist.log && uv run --no-sync python -m bko.evaluate sdnist <run> --folder runs/<run-id> --rows runs/<run-id>-rows/rows.jsonl --holdout <h> > runs/<run-id>-sdnist/sdnist.csv 2> runs/<run-id>-sdnist/sdnist.log </dev/null`:
  write one holdout's `bko-direct` replica fill of a P4 run's `rows` store back in its CRC
  excerpt's coding and score it under SDNist 2.3.0 in the environment `make sdnist-env` builds
  outside the lock. It makes no API call
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#evaluation) holds the paragraph).
- `test ! -e runs/<run-id>/likelihood.csv && mkdir -p runs/<run-id> && uv run --no-sync python -m bko.evaluate likelihood [<run>] --candidates <file> > runs/<run-id>/likelihood.csv 2> runs/<run-id>/likelihood.log`:
  split each cell's `bko` replica candidates at their median BKB log-probability and log whether
  the top halves' fidelity beats the bottom halves' on every measure (`gate separated=`). It makes
  no API call ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#evaluation)).
- `mkdir -p runs/<run-id>-trace && test ! -e runs/<run-id>-trace/trace.jsonl && test ! -e runs/<run-id>-trace/trace.log && uv run --no-sync python -m bko.evaluate trace <run> --folder runs/<run-id> --holdout <h> --arm <arm> [--record N] > runs/<run-id>-trace/trace.jsonl 2> runs/<run-id>-trace/trace.log </dev/null`:
  write the stored or re-derivable facts behind each record of one arm's fill of one holdout,
  refusing a re-draw whose digest differs from the `arm` line's sha256. It makes no API call
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#evaluation) holds the paragraph).
- `mkdir -p runs/<run-id> && test ! -e runs/<run-id>/attribution.csv && test ! -e runs/<run-id>/attribution.log && uv run --no-sync python -m bko.evaluate attribution <run> --trace runs/<trace-id>/trace.jsonl <more>... [--data-dir DIR] > runs/<run-id>/attribution.csv 2> runs/<run-id>/attribution.log </dev/null`:
  count, per fill of the trace files, what each record field can be attributed to: a knowledge
  fact, a donor mean, a training donor id, a prompt section only, or method and seed only. For a
  frame built from its records, such as `diabetes-codes`', TableShift's or a catalogued
  dataset's, it loads them, fetching the pinned archive into `data/` if absent. It makes no API
  call ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#evaluation) holds the paragraph).
- `mkdir -p runs/<run-id> && test ! -e runs/<run-id>/paired.csv && test ! -e runs/<run-id>/paired.log && uv run --no-sync python -m bko.evaluate paired <run> runs/<scores-id>/scores.csv --pair <arm>:<against> --measure <measure> --scope <scope> [--against-run <run2> --against-scores runs/<scores-id>/scores.csv] [--source <source>] [--confidence <level>] [--holm-with runs/<paired-id>/paired.csv]... [--holm-family NAME | --holm-size N] > runs/<run-id>/paired.csv 2> runs/<run-id>/paired.log </dev/null`:
  read each pair's contrast in any measure, scope and source of a run's scores, or of two runs'
  scores across their paired holdouts with `--against-run`, or, with
  `--kind <kind>... [--total] --ratio-from runs/<scores-id>/scores.csv` in place of `--measure`
  and `--scope`, in the kinds of a `contradictions --rows` CSV, or, with
  `--fidelity <measure>... --ratio-from runs/<scores-id>/scores.csv`, in the column shapes or
  column pair trends of a `truth` CSV, with `compare`'s corrected interval, a two-sided p and
  Holm's adjusted p over the invocation and its `--holm-with` files, or over the registered family
  `--holm-family` names or one of `--holm-size`, whose absent contrasts count at p = 1, and no
  verdict. It makes no API call
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#evaluation) holds the paragraph).
- `mkdir -p runs/<run-id> && test ! -e runs/<run-id>/accuracy.csv && test ! -e runs/<run-id>/accuracy.log && uv run --no-sync python -m bko.evaluate accuracy <run> runs/<scores-id>/scores.csv [--data-dir DIR] > runs/<run-id>/accuracy.csv 2> runs/<run-id>/accuracy.log </dev/null`:
  derive each holdout's accuracy at the 0.5 cutoff per arm, source and model from a
  fixed-partition run's recall, precision and held test prevalence, refusing a run with no fixed
  test split, one that sets `decontaminate`, and scores whose holdouts or arms are not the run's.
  It makes no API call
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#evaluation) holds the paragraph).
- `mkdir -p runs/<run-id> && test ! -e runs/<run-id>/means.csv && test ! -e runs/<run-id>/means.log && uv run --no-sync python -m bko.evaluate means <run> runs/<scores-id>/scores.csv --measure <measure>... --scope <scope>... [--source <source>]... > runs/<run-id>/means.csv 2> runs/<run-id>/means.log </dev/null`:
  write each arm's mean and sample standard deviation over its defined holdouts of any measure,
  scope and source of a run's scores, counting the blank ones, with no verdict, refusing scores
  whose holdouts or arms are not the run's. It makes no API call
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#evaluation) holds the paragraph).
- `mkdir -p runs/<run-id> && test ! -e runs/<run-id>/widening.csv && test ! -e runs/<run-id>/widening.log && env VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 uv run --no-sync python -m bko.evaluate widening <run> --against <run> $(printf -- '--folder %s ' runs/<slice-id> <more>...) $(printf -- '--against-folder %s ' runs/<slice-id> <more>...) [--data-dir DIR] > runs/<run-id>/widening.csv 2> runs/<run-id>/widening.log </dev/null`:
  score each `bko-direct` fill of two run families whole, less its widened records and less as
  many unwidened ones, each family dropping the `run` family's widened count, re-drawn under
  `trace`'s identity check, in the scores format `paired` reads, with no verdict. It makes no API
  call ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#evaluation) holds the paragraph).
- `uv run --no-sync python -m bko.evaluate launch <run-id> [<run>] [--runs-dir DIR] [--dry-run] [--in-flight N] [--parallel-attempts N] [--retries R] [--rehearse | --resume <calls.jsonl> [--ceiling USD]]`:
  start a new paid `score` run detached, kept awake and refused on battery power, into
  `runs/<run-id>/`, `<run>` defaulting to the run id's entry, passing `--fits` for a run with a
  bench arm; it spends money. It supervises the
  run and resumes an API-caused stop into `runs/<run-id>-resume-<k>/`, at most R times (its
  default in `launch --help`).
  `--resume <calls.jsonl>` resumes a stopped run into the new folder under the same checks, a
  ceiling or projection stop only with `--ceiling USD`, a ceiling for that resume alone, and
  `--rehearse` rehearses the run on canned replies into `runs/<run-id>/rehearsal/` for free
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#evaluation) holds the paid-run protocol).
- `uv run --no-sync python -m bko.evaluate queue run <tag> <run>=<first-folder-id>... --cpus N --gpus N [--runs-dir DIR] [--data-dir DIR]`,
  then `uv run --no-sync python -m bko.evaluate queue status <tag> [--runs-dir DIR]`: run each named
  free registered run's stages, its slices' `score`, `rows` and `panel`, the merges and the family
  readings, as jobs sharing the machine's cores, resuming a stopped tag by the same command; it
  refuses a paid run and makes no API call
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#evaluation) holds the paragraph).
- `uv run --no-sync python -m bko.ontology check`: check the mapping table against the pinned
  MONDO and HPO releases, fetching them into `data/` if absent
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#ontologies)).
- `mkdir -p scratchpad && uv run --no-sync python -m bko.ontology codes > scratchpad/icd9_codes.py && mv scratchpad/icd9_codes.py src/bko/ontology/icd9_codes.py`,
  then `make format`: regenerate the `diabetes-codes` frame's ICD-9 code rows from the pinned
  MONDO release and the cohort's codes, fetching both into `data/` if absent; the scratch file
  keeps a failed run from truncating the module. It makes no API call
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#ontologies)).
- `mkdir -p scratchpad && uv run --no-sync python -m bko.ontology codes --system icd10cm > scratchpad/icd10cm_codes.py && mv scratchpad/icd10cm_codes.py src/bko/ontology/icd10cm_codes.py`,
  then `make format`: regenerate NHAMCS's ICD-10-CM diagnosis rows from the pinned MONDO release
  and the NHAMCS archive's tokens, fetching both into `data/` if absent. It makes no API call
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#ontologies)).
- `mkdir -p scratchpad && uv run --no-sync python -m bko.ontology occupations --part low > scratchpad/occupation_codes_low.py && mv scratchpad/occupation_codes_low.py src/bko/ontology/occupation_codes_low.py`,
  and the same with `high`: regenerate ACS's occupation rows for SOC major groups below 31, or
  from 31 up, from the pinned OccO release and the ACS archive, fetching both into `data/` if
  absent and converting OccO with ROBOT (a JDK). It makes no API call
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#ontologies)).
- `mkdir -p scratchpad && uv run --no-sync python -m bko.ontology.cwe codes --part low > scratchpad/cwe_codes_low.py && mv scratchpad/cwe_codes_low.py src/bko/ontology/cwe_codes_low.py`,
  and the same with `mid` and `high`, then `make format`: regenerate the NVD frame's CWE rows for
  CWE ids below 400, from 400 to 999, or from 1000 up, from the pinned CWE 5.0 release, fetching
  it into `data/` if absent. It makes no API call
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#ontologies)).
- `mkdir -p scratchpad && uv run --no-sync python -m bko.ontology.automatic lexical diabetes > scratchpad/auto_lexical_diabetes_rows.py && mv scratchpad/auto_lexical_diabetes_rows.py src/bko/ontology/auto_lexical_diabetes_rows.py`,
  and the same with `diabetes-codes` into `auto_lexical_codes_rows.py`, then `make format`: build
  a frame's automatic mapping rows from its codebook and the pinned MONDO and HPO releases by
  cross-reference and label match, with no model, fetching both, and for `diabetes-codes` the
  Diabetes 130 archive, into `data/` if absent. It makes no API call
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#ontologies)).
- `mkdir -p scratchpad && uv run --no-sync python -m bko.generate.judge diabetes > scratchpad/auto_local_diabetes_rows.py && mv scratchpad/auto_local_diabetes_rows.py src/bko/ontology/auto_local_diabetes_rows.py`,
  and the same with `diabetes-codes --part low` into `auto_local_codes_rows_low.py` and
  `--part high` into `auto_local_codes_rows_high.py`, then `make format`: judge each candidate
  state of a frame's automatic mapping with the served local model, `gemma-4-26b-a4b-q8_0` by
  default, and write its verdict table, fetching the pinned MONDO and HPO releases, and for
  `diabetes-codes` the Diabetes 130 archive, into `data/` if absent. It makes no API call
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#generation), The mapping judge).
- `mkdir -p runs/<run-id> && test ! -e runs/<run-id>/hierarchy.csv && test ! -e runs/<run-id>/hierarchy.log && uv run --no-sync python -m bko.ontology elk > runs/<run-id>/hierarchy.csv 2> runs/<run-id>/hierarchy.log </dev/null`:
  classify the pinned MONDO and HPO OWL releases with ELK through ROBOT and list each in-scope
  ancestor pair that the classification or the loaded hierarchy holds and the other lacks. It
  needs a JDK and makes no API call ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#elk-comparison)).
- `uv run --no-sync pytest tests/test_ontology_pinned_releases.py tests/test_ontology_groups_pinned.py tests/test_generate_draw_pinned.py --releases -q -p no:cacheprovider --no-cov </dev/null`:
  check the table, the fusion reproduction, the `diabetes-groups` frame's `is_a` pairs,
  `bko-draw`'s plan of every dataset, the direct arms that refuse SUPPORT2, PhysioNet 2012,
  NHAMCS or ACS, and one Synthea fill of `bko-draw-logic` against the pinned releases and archives
  already in `data/`
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#ontologies)).
- `uv run --no-sync pytest tests/test_evidence_hashes.py --evidence -q -p no:cacheprovider --no-cov </dev/null`:
  check that each file name or path a Runs cell of `docs/EVIDENCE.md` cites by sha256 still
  holds those bytes under `runs/` or the `scratchpad/` directory the cell names
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#runs)).
- `uv run --no-sync pytest tests/test_evidence_figures.py --evidence -q -p no:cacheprovider --no-cov </dev/null`:
  check that each Result figure of `docs/EVIDENCE.md` the test file lists still equals what
  `paired`, called in process on its run folder under `runs/`, derives
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#runs)).
- `uv run --no-sync python -m bko.gaps uci`, `uv run --no-sync python -m bko.gaps support2`,
  `uv run --no-sync python -m bko.gaps acs`, `uv run --no-sync python -m bko.gaps nhanes`,
  `uv run --no-sync python -m bko.gaps nhamcs`, `uv run --no-sync python -m bko.gaps physionet2012`,
  `uv run --no-sync python -m bko.gaps crc-ma`, `uv run --no-sync python -m bko.gaps crc-tx`,
  `uv run --no-sync python -m bko.gaps crc-national`, `uv run --no-sync python -m bko.gaps nvd`,
  `uv run --no-sync python -m bko.gaps vcdb` or `uv run --no-sync python -m bko.gaps synthea`:
  list the gaps under each BKO gap definition and the count-based gaps of the UCI, SUPPORT2, ACS,
  NHANES, NHAMCS, PhysioNet 2012, CRC excerpt (`crc-ma`, `crc-tx`, `crc-national`), NVD or VCDB
  training split, or of the Synthea population before
  and after each of E2's ablations
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#gap-detection)).
- `uv run --no-sync python -m bko.gaps first-flag`: remove each whole E2 ablation's cases one at a
  time in its seed's draw order and list, per detector and truth item, the removed count at which
  the item is first flagged ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#gap-detection)).
- `mkdir -p runs/<run-id> && test ! -e runs/<run-id>/contradictions.csv && uv run --no-sync python -m bko.evaluate contradictions [--dataset NAME]... > runs/<run-id>/contradictions.csv 2> runs/<run-id>/contradictions.log </dev/null`:
  list where each mapped frame's training split contradicts its ontology, in the five kinds of ADR
  `research/data-contradiction-handling`: UCI's, Synthea's and Diabetes 130's frames, or those
  `--dataset` names, such as `support2`, `acs`, `nhanes`, `nhamcs`, `physionet2012`, `crc-ma`,
  `crc-tx`, `crc-national`, `nvd` or `vcdb`. It makes no API call ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#gap-detection)).
- `mkdir -p runs/<run-id> && test ! -e runs/<run-id>/contradictions.csv && test ! -e runs/<run-id>/contradictions.log && uv run --no-sync python -m bko.evaluate contradictions <run> [--runs-dir DIR] $(printf -- '--rows %s ' runs/<store-id>-rows/rows.jsonl <more>...) > runs/<run-id>/contradictions.csv 2> runs/<run-id>/contradictions.log </dev/null`:
  count those kinds and the three Diabetes coherence rules' breaks in each fill's added rows of a
  run's `rows` stores, `--rows` once per slice's store. It makes no API call
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#gap-detection)).
- `uv run --no-sync python -m bko.evaluate cell <dataset> [--data-dir DIR]`: print a dataset's
  removed cell, the label-1 cell with the most training records among those the count filter
  passes, with its training count, thin fraction, cutoff and the training split's sha256, or
  exit 2 for a dataset the filter excludes. It fetches the dataset's pinned archive into `data/` if
  absent and writes no output file. It fits, draws and scores nothing, and makes no API call
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#evaluation) holds the paragraph).
- `uv run --no-sync python -m bko.generate per-subgroup --guidance summary --log runs/<run-id>/calls.jsonl`:
  generate candidate records for E1's count-based gap request through the Anthropic Messages API,
  or for the completeness request with `--request completeness`. It spends money and needs an
  Anthropic credential ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#generation)).
- `uv run --no-sync python -m bko.generate.local {fetch,serve-command,probe} <model>`: fetch and
  verify an on-device model's pinned weights into `data/models/`, print the `llama-server` argv
  that serves it on `127.0.0.1`, or probe the running server with one call. It makes no API call
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#generation), Local models).
- `uv run --no-sync python -m bko.slm {fetch,train,score}`: fetch and verify the pinned OLMo 3 7B
  weights, fine-tune a LoRA adapter on one arm's training set at one holdout of a recorded run,
  or score its test records' P(yes) into `slm-probabilities.csv`. It makes no API call, runs on
  MPS for hours, and keeps every adapter under `data/models/`
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#language-model-classifier)).
- `uv run --no-sync python -m bko.fusion runs/<run-id>/candidates.jsonl`: read a completeness run's
  candidates, join the ones that pass validation to the training records of their cell, and list
  what closed, stayed open and is new under each BKO gap definition. It makes no API call
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#gap-closure) holds the guarded pair of commands).
- A targeted run while working:

  ```
  uv run --no-sync pytest tests/<file> -q -p no:cacheprovider --no-cov </dev/null
  ```

[`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#make-targets) holds every Make target, what the gate
runs, and its hazards.

## Layout

```
synthetic/
├── AGENTS.md / CLAUDE.md / GEMINI.md / README.md / LICENSE / Makefile / pyproject.toml / uv.lock
├── ruff.toml / ty.toml / pyrightconfig.json
├── data/        # downloaded datasets, gitignored, written by `bko.datasets`
├── runs/        # run folders and queue/ state, gitignored (docs/DEVELOPMENT.md#runs)
├── docs/        # research plan, background, architecture, roadmap, evidence, ADRs (index below)
├── papers/      # the team's source PDFs, gitignored and local only
├── tasks/       # the open task sets: one unit per PR (tasks/<set>-index.md)
├── src/bko/     # one subpackage per pipeline stage, plus core, each with a README
├── presentations/ # Marp slide decks; `marp` renders PDF or PPTX locally, gitignored
├── video/       # ManimGL scenes for the demo video; rendered output gitignored (video/README.md)
├── bench/       # benchmark tools, each in a hashed env outside the lock (docs/DEVELOPMENT.md)
├── tools/       # the repository's own checkers, run by `make check` (tools/README.md)
└── tests/
```

## Gotchas

- **synthcity is not a dependency.** It pins `torch<2.3` and `numpy<2.0` and does not resolve on
  Python 3.14 (ADR `tooling/python-314-without-synthcity`). Evaluation uses SDMetrics and
  scikit-learn.
- **pybkb is not a dependency.** It pins Python ~3.11 and numpy 1.24.4, so it does not resolve
  here. `bko.bkb` holds the part of it this project ports (ADR `research/bkb-layer-source`), and
  its test fixtures are exported from pybkb outside the lock
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#bkb-fixtures)).
- **ManimGL is not a dependency.** It lives in `video/.venv`, built by `make video-env` from a
  hashed requirements file; `uv pip sync` there leaves `uv.lock` and `.venv` untouched, and nothing
  under `src/`, `tests/` or `tools/` imports `manimlib` (ADR `tooling/video-scenes-outside-the-lock`).
- **SynthEval is not a dependency.** It lives in `bench/syntheval/.venv`, built by
  `make syntheval-env` from a hashed requirements file; on macOS it needs `brew install libomp`.
  `bko` runs its script as a subprocess, the gate never imports it, and `make syntheval-test` runs
  the script's real test (ADR `tooling/benchmark-tools-outside-the-lock`).
- **SDNist is not a dependency.** It lives in `bench/sdnist/.venv`, built by `make sdnist-env` on
  Python 3.11 from a hashed requirements file, since SDNist 2.3.0's exact numpy and scipy
  requirements need Python below 3.12. `bko` runs its script as a subprocess, the gate never
  imports it, and `make sdnist-test` runs the script's real test (ADR
  `research/crc-acs-comparison`).
- **ARF, ForestDiffusion, TabSyn, CuTS, GReaT, REaLTabFormer and TabPFN are not dependencies.**
  Each lives in `bench/<tool>/.venv`, built by `make <tool>-env` from a hashed requirements file;
  `bko.baselines.bench` runs a generator's `fit.py` as a child process that fits once and draws on
  demand, `bko.evaluate.bench_classifier` runs TabPFN's `predict.py` once per fit, and the gate
  tests both with a fake child and never imports a tool (ADR
  `tooling/out-of-lock-comparator-arms`).
- **TabSyn, CuTS, GReaT, REaLTabFormer and TabPFN run on CUDA only.** This project's Mac has
  none, so their runs and `make <tool>-test` run on the second and third machines, each Linux on
  aarch64 with an NVIDIA GB10 (ADRs `research/modern-comparators` and
  `research/language-model-comparators`).
  TabPFN's pinned checkpoint is licensed for non-commercial use, personal to each user who
  accepts it, so it stays out of the default panel and the app (ADR `research/modern-comparators`).
- **`make setup` installs every declared extra: `dev`, `data`, `synth`, `eval`, `ontology`, `llm`,
  `app` and `slm`.** ADR `tooling/uv-ruff-ty` says when a new extra joins `make setup`, and
  [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#environment) says how to try one before it does. Never
  `uv pip install`: it resolves past the lock and `make synced` refuses the result.
- **The gate never re-locks or installs.** Every gate step runs `uv run --no-sync`, and the install
  targets refuse a lock that disagrees with `pyproject.toml`. After editing a dependency, run
  `uv lock`, then `make setup`.
- **Downloaded data lives under the gitignored `data/`, and the gate never reads it.** Tests build
  their input in `tmp_path`, except the release tests, which run only with `--releases`
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#ontologies)), and the run-folder test, which reads
  `runs/` and `scratchpad/` only with `--evidence`;
  [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#data) has the commands.
- **Paid tests need `--live`, and a session guard fails any other test that reaches the API.**
  `tests/conftest.py` refuses an Anthropic request made anywhere but a `live` test's body
  ([`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#gate-hazards)). Give a test a fake client instead.
- **Stage new files before running the gate.** `make sizes` and several repository tests read
  `git ls-files`, so an untracked file is invisible to them.
- **`ruff format` formats Python inside markdown fences**, so an unformatted ```` ```python ````
  block in any doc fails `make lint`. Use a bare fence for a snippet that is not valid Python.
- **Never write a count, duration or other figure that moves** (test counts, file counts,
  runtimes). Cite the command that derives it instead; `uv run pytest --collect-only -q` prints the
  test count.

## Code style

- Python 3.14, 4-space indent, 100-character lines, double quotes (ruff-enforced).
- Google-style docstrings; full type annotations on every function and attribute.
- No `print()` in library code (use logging); no commented-out code.
- Absolute imports only.

## Documentation

- **One home per kind of statement** (ADR `tooling/one-home-per-kind-of-statement`). Point at the
  home rather than copying it.
- **State the current fact only.** Docs say what is true now, with its reason. No change-history
  narration; git holds history. `tests/test_no_history_narration.py` enforces this for this file,
  `CLAUDE.md`, `GEMINI.md`, `README.md`, `docs/DEVELOPMENT.md`, `tools/README.md` and every
  `src/**/README.md`.
- **Prose describes guards; it never licenses a change** (ADR
  `tooling/prose-describes-guards-never-licenses-changes`). Run the guard or read its assertion.
- **ADRs have no index and no numbers.** Discover them with `docs/adr/**/*.md` and read their
  frontmatter; [`docs/adr/README.md`](docs/adr/README.md) holds the format. A record whose decision
  no longer exists is deleted, not archived.
- **A quotation mark means byte-for-byte.** Paraphrase without them.
- **Cite works through the registry.** [`docs/literature.md`](docs/literature.md) holds every work;
  `docs/RESEARCH.md` and `docs/IDEAS.md` cite it reference-style. `tests/test_docs_citations.py`
  checks citations, relative links and anchors across the docs, and that a link reading "section N"
  points at section N.
- **Task sets:** `tasks/<set>-index.md` is a set's graph and status board, and each unit is one PR.
  A landed unit's file is deleted after rehoming what it deferred; a set gets no companion page
  under `docs/`. `tests/test_task_units.py` enforces the unit schema.
- **Deferred work goes to [`tasks/CLEANUP.md`](tasks/CLEANUP.md).** A review finding left outside
  its change's boundary, or a small owed fix, is filed there under a `cleanup:<topic>/<slug>` key
  with its blocker, not left in a plan or a chat. Read it before scoping a change and pay what sits
  in the surface you touch. `tests/test_cleanup_backlog.py` enforces its contract.

**Document index:**

- Research plan, success criteria, datasets, source reconciliation:
  [`docs/RESEARCH.md`](docs/RESEARCH.md)
- Background, explained from scratch: [`docs/BACKGROUND.md`](docs/BACKGROUND.md)
- Architecture and pipeline: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- Milestones and workload: [`docs/ROADMAP.md`](docs/ROADMAP.md); work units:
  [`tasks/experiments-index.md`](tasks/experiments-index.md) and
  [`tasks/direct-index.md`](tasks/direct-index.md)
- Results register: [`docs/EVIDENCE.md`](docs/EVIDENCE.md)
- Deferred cleanup and its blockers: [`tasks/CLEANUP.md`](tasks/CLEANUP.md)
- Unscheduled ideas: [`docs/IDEAS.md`](docs/IDEAS.md); market and regulation:
  [`docs/MARKET.md`](docs/MARKET.md)
- Citation registry: [`docs/literature.md`](docs/literature.md)
- Environment, data, platforms, Make targets, gate hazards:
  [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md)
- Decisions: [`docs/adr/`](docs/adr/README.md)
- The repository's own checkers: [`tools/README.md`](tools/README.md)
- Each pipeline stage: `src/bko/<stage>/README.md`

## Agent configuration

No `.codex/config.toml`: Codex's only project-level levers are the repo-wide `approval_policy` and
`sandbox_mode`, which are postures for each developer to choose rather than per-command grants.
