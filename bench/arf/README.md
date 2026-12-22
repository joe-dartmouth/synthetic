# `bench/arf/`: ARF outside the lock

Adversarial random forests ([`watson-2023`](../../docs/literature.md#tabular-generators)) run here
as the comparator arm `arf`, from the repository `bips-hb/arfpy` at the commit `upstream.lock`
names, in its own hashed environment on uv's managed Python 3.12 (ADR
[`research/tree-ensemble-comparators`](../../docs/adr/research/tree-ensemble-comparators.md)). The
PyPI release calls `np.in1d`, which NumPy 2 lacks; the commit calls `np.isin`.

- `requirements.in` names arfpy's dependencies; `requirements.txt` is compiled from it with hashes
  for Python 3.12. arfpy itself is not installed: `make arf-env` clones it into the gitignored
  `upstream/`, fetching the commit into an existing clone that lacks it, and refuses another
  origin, a `git rev-parse HEAD` other than `upstream.lock`'s commit, and a tree holding any file
  but bytecode that the commit does not.
- `fit.py` fits `arf` and `forde` at their defaults on the training rows, the categorical columns
  and the label as pandas categories, then draws with `forge(n)` through
  `bench/common/session.py`. `forge` draws each leaf the pinned SciPy refuses, a one-record
  leaf's NaN spread or a zero spread whose mean sits on its bound, as its mean, as arfpy's
  comment intends; every leaf SciPy accepts keeps its bytes. Each call with such a leaf writes
  one line, `arf: point-mass leaves=<k> of <n>` with its counts by cause, to stderr, the fit's
  log, whose tail `fits.jsonl` keeps as `log_tail`. It refuses an arfpy that reaches SciPy
  other than through `forge`'s one `scipy.stats.truncnorm` call, and its provenance names the
  change. It seeds NumPy's global generator, which arfpy draws from, before the fit, refuses an
  `upstream/` at another commit or with a file its commit does not hold, reads its command line
  and writes its provenance file through `bench/common/fit_script.py`, and imports no `bko`;
  `bko.baselines.bench` runs it as a child process (ADR
  [`tooling/out-of-lock-comparator-arms`](../../docs/adr/tooling/out-of-lock-comparator-arms.md)).
- `tests/test_fit.py` fills the common split's quota (`tests/_baselines_fixtures.py`,
  `common_split`) through the in-lock runner with a real fit, twice, and checks the frame's
  columns, the quota per cell, equal bytes at one seed and the record's `implementation` against
  `upstream.lock`.

`make arf-env` builds `.venv` here and clones `upstream/`; `make arf-test` runs the test; neither
is part of the gate ([`docs/DEVELOPMENT.md`](../../docs/DEVELOPMENT.md#benchmark-environments)).
