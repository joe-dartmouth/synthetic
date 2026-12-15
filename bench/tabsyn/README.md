# `bench/tabsyn/`: TabSyn outside the lock

TabSyn ([`zhang-2024`](../../docs/literature.md#tabular-generators)) runs here as the comparator
arm `tabsyn`, from the repository `amazon-science/tabsyn` at the commit `upstream.lock` names, in
its own hashed environment on uv's managed Python 3.12, on CUDA (ADR
[`research/modern-comparators`](../../docs/adr/research/modern-comparators.md)).

- `requirements.in` names torch 2.14.1 and what upstream's `tabsyn/` and `src/` import;
  `requirements.txt` is compiled from it with hashes for Python 3.12. TabSyn itself is not
  installed: `make tabsyn-env` clones it into the gitignored `upstream/` under the checks
  `bench/arf/README.md` lists.
- `zero/` stands in for `libzero`, which needs Python below 3.12, with the four calls upstream's
  `src` makes of it.
- `fit.py` copies upstream's sources into the work directory, writes the training split as
  upstream's arrays and `info.json` with a seeded selection split carved from it, trains the VAE,
  then the diffusion model, at the spec's epochs, writing the diffusion's loss to stderr every 100
  epochs, and samples at the spec's steps through `bench/common/session.py`. Its docstring lists
  each change it makes to the run, which the provenance file's `implementation` names. It seeds
  torch, NumPy and `random`, turns deterministic algorithms and TF32 on, refuses an `upstream/` at
  another commit or with a file its commit does not hold, and imports no `bko`;
  `bko.baselines.bench` runs it as a child process (ADR
  [`tooling/out-of-lock-comparator-arms`](../../docs/adr/tooling/out-of-lock-comparator-arms.md)).
- `tests/test_fit.py` checks that `zero` resolves here and stands in for `libzero`'s four calls,
  that each capped module calls `range` once, the data folder `fit.py` writes, its refusals and
  its written draw, and that the selection split is carved from the training rows, then fills the common split's quota (`tests/_baselines_fixtures.py`,
  `common_split`) through the in-lock runner on CUDA with the epochs cut, twice, and checks the
  frame's columns, the quota per cell, equal rows at one seed and the record's `implementation`.

`make tabsyn-env` builds `.venv` here and clones `upstream/`; `make tabsyn-test` runs the test on
a CUDA host; neither is part of the gate
([`docs/DEVELOPMENT.md`](../../docs/DEVELOPMENT.md#benchmark-environments)).
