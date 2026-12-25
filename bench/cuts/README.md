# `bench/cuts/`: CuTS outside the lock

CuTS ([`vero-2024`](../../docs/literature.md#knowledge-guided-generation)) runs here as the
comparator arm `cuts`, from the repository `eth-sri/cuts` at the commit `upstream.lock` names, in
its own hashed environment on uv's managed Python 3.12, on CUDA (ADR
[`research/modern-comparators`](../../docs/adr/research/modern-comparators.md)). Its program
states K, the mapping table and its pinned releases, and nothing else:
`bko.baselines.cuts_constraints` writes it into the spec's parameters.

- `requirements.in` names torch 2.14.1 and what upstream's synthesizer imports;
  `requirements.txt` is compiled from it with hashes for Python 3.12. CuTS itself is not
  installed: `make cuts-env` clones it into the gitignored `upstream/` under the checks
  `bench/arf/README.md` lists.
- `fit.py` builds the frame as a dataset of upstream's `BaseDataset` from `schema.json`, fits
  the base model and fine-tunes it on K's program at the spec's epochs, upstream's per-epoch lines
  on, writing a stderr line as each phase starts, and answers each
  stratum's draw by upstream's rejection sampling under the stratum's conditions and K's, through
  `bench/common/session.py`; a draw whose trials accept no row returns none, and the runner asks
  again, up to the spec's `limit`. It refuses parameters without K's constraints or with another
  frame's, seeds torch, NumPy and `random`, turns deterministic algorithms and TF32 on, refuses an
  `upstream/` at another commit or with a file its commit does not hold, and imports no `bko`;
  `bko.baselines.bench` runs it as a child process (ADR
  [`tooling/out-of-lock-comparator-arms`](../../docs/adr/tooling/out-of-lock-comparator-arms.md)).
- `tests/test_fit.py` checks the program a stratum's draw is sampled under, the script's
  refusals and its conditions, then fills the common split's quota (`tests/_baselines_fixtures.py`,
  `common_split`) through the in-lock runner on CUDA with the epochs cut and the UCI frame's
  constraints, one implication among them, twice, and checks the
  frame's columns, the quota per cell, equal rows at one seed and the record's `implementation`.
  A program no row can meet draws no row and ends in a shortfall.

`make cuts-env` builds `.venv` here and clones `upstream/`; `make cuts-test` runs the test on a
CUDA host; neither is part of the gate
([`docs/DEVELOPMENT.md`](../../docs/DEVELOPMENT.md#benchmark-environments)).
