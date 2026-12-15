.NOTPARALLEL:
.PHONY: setup sync lint format typecheck test sizes rebased rebased-final synced check cells synthea reproduce app video-env video syntheval-env syntheval-test sdnist-env sdnist-test arf-env arf-test forest-diffusion-env forest-diffusion-test tabpfn-env tabpfn-test tabsyn-env tabsyn-test cuts-env cuts-test great-env great-test realtabformer-env realtabformer-test

# Install the extras the gate needs from the lock (ADR tooling/uv-ruff-ty says when an extra joins
# this line). `--locked` refuses a lock that disagrees with pyproject.toml rather than rewriting it;
# the interpreter flag is one of the pin's homes `tests/test_repo_gate.py` checks.
setup:
	uv sync --locked --python 3.14 --extra dev --extra data --extra synth --extra eval --extra ontology --extra llm --extra app --extra slm

# Install the exact lock across every extra.
sync:
	uv sync --locked --all-extras

# Every step below runs with `--no-sync`: the gate measures the environment `make setup` built and
# never re-locks or installs, so `synced` has the last word on what is installed.

# Lint and formatting check; writes nothing.
lint:
	uv run --no-sync ruff check .
	uv run --no-sync ruff format --check .

# Apply formatting, including Python fenced in markdown. Not part of the gate.
format:
	uv run --no-sync ruff format .

# Static type check.
typecheck:
	uv run --no-sync ty check

# Run the suite across all cores with coverage. `[tool.coverage.*]` in pyproject.toml holds the
# measured sources, branch coverage and the floor; `worksteal` keeps the wall clock stable when a
# few tests dominate.
test:
	uv run --no-sync pytest -n auto --dist worksteal --cov

# Refuse a tree that `origin/main` has moved past (ADR tooling/refuse-a-stale-trunk-ref).
rebased:
	uv run --no-sync python -m tools.check_rebased

# The same question at the end of `make check`, since the trunk can move while the tests run.
rebased-final:
	@echo "rebased-final: asking again whether the trunk moved while the gate ran"
	uv run --no-sync python -m tools.check_rebased

# Refuse an environment whose installed packages disagree with `uv.lock`.
synced:
	uv run --no-sync python -m tools.check_lock_drift

# Refuse a tracked Python file over its line cap (ADR tooling/file-size-cap).
sizes:
	uv run --no-sync python -m tools.check_file_size

# Fetch UCI Heart Disease into data/ if absent, verify it, and print the training split's
# age-sex subgroup-label cell counts as CSV (docs/DEVELOPMENT.md, Data). Not part of the gate.
# `@` keeps make from echoing the command into stdout, so `make cells > counts.csv` is pure CSV.
cells:
	@uv run --no-sync python -m bko.datasets cells

# Generate the pinned Synthea population into data/ if absent (needs a JDK; JAVA_HOME is
# honored), ablate the default cell, and print the cell counts before and after as CSV.
synthea:
	@uv run --no-sync python -m bko.datasets synthea

# Rebuild Santos et al.'s MONDO/DO fusion example from the pinned releases (fetched into data/ if
# absent) and print one CSV row per quantity the paper reports (docs/DEVELOPMENT.md, Fusion
# reproduction). Not part of the gate.
reproduce:
	@uv run --no-sync python -m bko.ontology reproduce

# Serve the Streamlit interface on 127.0.0.1:8501 until interrupted (docs/DEVELOPMENT.md, App).
# Not part of the gate; a live BKO fill spends money. The flags are the app's whole configuration
# (ADR research/streamlit-app-design).
app:
	uv run --no-sync python -m streamlit run src/bko/app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false --runner.fastReruns false --server.fileWatcherType none --client.toolbarMode minimal

# Build ManimGL's own environment in video/.venv from the hashed video/requirements.txt (ADR
# tooling/video-scenes-outside-the-lock). Not part of the gate; it installs outside the lock and
# leaves uv.lock and .venv untouched. The interpreter flag is video/.venv's, not one of the
# project pin's homes.
video-env:
	uv venv --allow-existing --python 3.14 video/.venv
	uv pip sync --python video/.venv/bin/python --require-hashes --only-binary :all: video/requirements.txt

# Render every scene of the demo video and join them into video/media/bko-demo.mp4
# (docs/DEVELOPMENT.md, Video). Not part of the gate; needs make video-env and FFmpeg.
video:
	@test -x video/.venv/bin/python || { echo "video: no video/.venv; run make video-env" >&2; exit 2; }
	@PYTHONPATH=src:. video/.venv/bin/python -m video.render

# Build SynthEval's own environment in bench/syntheval/.venv from the hashed
# bench/syntheval/requirements.txt (ADR tooling/benchmark-tools-outside-the-lock). Not part of the
# gate; it installs outside the lock and leaves uv.lock and .venv untouched. On macOS LightGBM,
# which SynthEval imports, needs Homebrew's libomp. The interpreter flag is the environment's, not
# one of the project pin's homes.
syntheval-env:
	uv venv --allow-existing --python 3.14 bench/syntheval/.venv
	uv pip sync --python bench/syntheval/.venv/bin/python --require-hashes --only-binary :all: bench/syntheval/requirements.txt

# Score a tiny fixture fill with the real SynthEval through bench/syntheval/score.py
# (docs/DEVELOPMENT.md, Benchmark environments). Not part of the gate; needs make syntheval-env.
syntheval-test:
	@test -x bench/syntheval/.venv/bin/python || { echo "syntheval-test: no bench/syntheval/.venv; run make syntheval-env" >&2; exit 2; }
	uv run --no-sync pytest bench/syntheval/tests -q -p no:cacheprovider --no-cov

# Build SDNist 2.3.0's own environment in bench/sdnist/.venv from the hashed
# bench/sdnist/requirements.txt (ADR tooling/benchmark-tools-outside-the-lock). Not part of the
# gate; it installs outside the lock and leaves uv.lock and .venv untouched. SDNist 2.3.0 needs
# Python 3.11; the interpreter flag is the environment's, not one of the project pin's homes.
sdnist-env:
	uv venv --allow-existing --python 3.11 bench/sdnist/.venv
	uv pip sync --python bench/sdnist/.venv/bin/python --require-hashes --only-binary :all: bench/sdnist/requirements.txt

# Score the CRC bundle's Massachusetts excerpt with the real SDNist through bench/sdnist/score.py
# (docs/DEVELOPMENT.md, Benchmark environments). Not part of the gate; needs make sdnist-env and
# the bundle's snapshot under data/.
sdnist-test:
	@test -x bench/sdnist/.venv/bin/python || { echo "sdnist-test: no bench/sdnist/.venv; run make sdnist-env" >&2; exit 2; }
	uv run --no-sync pytest bench/sdnist/tests -q -p no:cacheprovider --no-cov

# Refuse an existing bench/<tool>/.venv whose interpreter is not one of uv's managed Pythons, which
# `uv venv --allow-existing` would otherwise keep. Every comparator's environment is uv's managed
# Python 3.12, which carries the headers GReaT's torch.compile builds against (ADR
# tooling/out-of-lock-comparator-arms, Environments). $(1) is the tool.
define require-managed
	@cfg=bench/$(1)/.venv/pyvenv.cfg; managed="$$(uv python dir)"; \
	if test -f $$cfg; then \
	  home="$$(sed -n 's/^home = //p' $$cfg)"; \
	  case "$$home" in "$$managed"/*) ;; *) echo "$(1)-env: bench/$(1)/.venv runs $$home, not uv's managed Python under $$managed; delete bench/$(1)/.venv, then run make $(1)-env" >&2; exit 1;; esac; \
	fi
endef

# Clone the repository bench/<tool>/upstream.lock names into the gitignored bench/<tool>/upstream/
# at its commit (ADR tooling/out-of-lock-comparator-arms). The lock's URL must be https://; an
# existing clone must have it as its origin, and it fetches the commit when the clone lacks it.
# After the checkout, `git rev-parse HEAD` must be the commit and `git status` must list no file
# but Python's bytecode. $(1) is the tool.
define clone-upstream
	@read -r url commit < bench/$(1)/upstream.lock; \
	up=bench/$(1)/upstream; \
	fail() { echo "$(1)-env: $$*" >&2; exit 1; }; \
	case "$$url" in https://*) ;; *) fail "bench/$(1)/upstream.lock names $$url, not an https:// URL";; esac; \
	test -d $$up/.git || git clone --quiet --no-checkout "$$url" $$up || fail "cannot clone $$url"; \
	test "$$(git -C $$up remote get-url origin)" = "$$url" || fail "$$up's origin is not $$url"; \
	git -C $$up cat-file -e "$$commit^{commit}" 2>/dev/null || git -C $$up fetch --quiet origin "$$commit" || fail "cannot fetch $$commit"; \
	git -C $$up checkout --quiet --detach "$$commit" || fail "cannot check out $$commit"; \
	test "$$(git -C $$up rev-parse HEAD)" = "$$commit" || fail "$$up is not at the commit bench/$(1)/upstream.lock names"; \
	test -z "$$(git -C $$up status --porcelain --untracked-files=all -- . ':(exclude,glob)**/__pycache__/**')" || fail "$$up holds files its commit does not"
endef

# Build ARF's own environment in bench/arf/.venv from the hashed bench/arf/requirements.txt, then
# clone arfpy at the commit bench/arf/upstream.lock names (ADR research/tree-ensemble-comparators).
# Not part of the gate; it installs outside the lock and leaves uv.lock and .venv untouched. It
# builds on uv's managed Python (require-managed).
arf-env:
	$(call require-managed,arf)
	uv venv --allow-existing --managed-python --python 3.12 bench/arf/.venv
	uv pip sync --python bench/arf/.venv/bin/python --require-hashes --only-binary :all: bench/arf/requirements.txt
	$(call clone-upstream,arf)

# Fit ARF for real on a small split through bench/arf/fit.py (docs/DEVELOPMENT.md, Benchmark
# environments). Not part of the gate; needs make arf-env. `python -m` puts the repository root on
# sys.path, so the test reads the split from tests/_baselines_fixtures.py.
arf-test:
	@test -x bench/arf/.venv/bin/python || { echo "arf-test: no bench/arf/.venv; run make arf-env" >&2; exit 2; }
	uv run --no-sync python -m pytest bench/arf/tests -q -p no:cacheprovider --no-cov

# Build ForestDiffusion's own environment in bench/forest-diffusion/.venv from the hashed
# bench/forest-diffusion/requirements.txt (ADR research/tree-ensemble-comparators). Not part of the
# gate; it installs outside the lock and leaves uv.lock and .venv untouched. On macOS LightGBM,
# which ForestDiffusion imports, needs Homebrew's libomp. It builds on uv's managed Python
# (require-managed).
forest-diffusion-env:
	$(call require-managed,forest-diffusion)
	uv venv --allow-existing --managed-python --python 3.12 bench/forest-diffusion/.venv
	uv pip sync --python bench/forest-diffusion/.venv/bin/python --require-hashes --only-binary :all: bench/forest-diffusion/requirements.txt

# Fit ForestDiffusion for real on a small split through bench/forest-diffusion/fit.py
# (docs/DEVELOPMENT.md, Benchmark environments). Not part of the gate; needs make
# forest-diffusion-env. `python -m` puts the repository root on sys.path, as for arf-test.
forest-diffusion-test:
	@test -x bench/forest-diffusion/.venv/bin/python || { echo "forest-diffusion-test: no bench/forest-diffusion/.venv; run make forest-diffusion-env" >&2; exit 2; }
	uv run --no-sync python -m pytest bench/forest-diffusion/tests -q -p no:cacheprovider --no-cov

# Build TabPFN's own environment in bench/tabpfn/.venv from the hashed bench/tabpfn/requirements.txt
# (ADR research/modern-comparators). Not part of the gate; it installs outside the lock and leaves
# uv.lock and .venv untouched. Its weights are fetched by the parent, never by the tool. It builds
# on uv's managed Python (require-managed).
tabpfn-env:
	$(call require-managed,tabpfn)
	uv venv --allow-existing --managed-python --python 3.12 bench/tabpfn/.venv
	uv pip sync --python bench/tabpfn/.venv/bin/python --require-hashes --only-binary :all: bench/tabpfn/requirements.txt

# Score the common split with the real TabPFN through bench/tabpfn/predict.py on CUDA
# (docs/DEVELOPMENT.md, Benchmark environments). Not part of the gate; needs make tabpfn-env, a
# CUDA device and the pinned weights, which the test fetches into data/ if absent.
tabpfn-test:
	@test -x bench/tabpfn/.venv/bin/python || { echo "tabpfn-test: no bench/tabpfn/.venv; run make tabpfn-env" >&2; exit 2; }
	uv run --no-sync python -m pytest bench/tabpfn/tests -q -p no:cacheprovider --no-cov

# Build TabSyn's own environment in bench/tabsyn/.venv from the hashed bench/tabsyn/requirements.txt,
# then clone TabSyn at the commit bench/tabsyn/upstream.lock names (ADR research/modern-comparators).
# Not part of the gate; it installs outside the lock and leaves uv.lock and .venv untouched. It
# builds on uv's managed Python (require-managed).
tabsyn-env:
	$(call require-managed,tabsyn)
	uv venv --allow-existing --managed-python --python 3.12 bench/tabsyn/.venv
	uv pip sync --python bench/tabsyn/.venv/bin/python --require-hashes --only-binary :all: bench/tabsyn/requirements.txt
	$(call clone-upstream,tabsyn)

# Fit TabSyn for real, epochs cut, on a small split through bench/tabsyn/fit.py on CUDA
# (docs/DEVELOPMENT.md, Benchmark environments). Not part of the gate; needs make tabsyn-env.
tabsyn-test:
	@test -x bench/tabsyn/.venv/bin/python || { echo "tabsyn-test: no bench/tabsyn/.venv; run make tabsyn-env" >&2; exit 2; }
	uv run --no-sync python -m pytest bench/tabsyn/tests -q -p no:cacheprovider --no-cov

# Build CuTS's own environment in bench/cuts/.venv from the hashed bench/cuts/requirements.txt, then
# clone CuTS at the commit bench/cuts/upstream.lock names (ADR research/modern-comparators). Not
# part of the gate; it installs outside the lock and leaves uv.lock and .venv untouched. It builds
# on uv's managed Python (require-managed).
cuts-env:
	$(call require-managed,cuts)
	uv venv --allow-existing --managed-python --python 3.12 bench/cuts/.venv
	uv pip sync --python bench/cuts/.venv/bin/python --require-hashes --only-binary :all: bench/cuts/requirements.txt
	$(call clone-upstream,cuts)

# Fit CuTS for real, epochs cut, on a small split through bench/cuts/fit.py on CUDA
# (docs/DEVELOPMENT.md, Benchmark environments). Not part of the gate; needs make cuts-env.
cuts-test:
	@test -x bench/cuts/.venv/bin/python || { echo "cuts-test: no bench/cuts/.venv; run make cuts-env" >&2; exit 2; }
	uv run --no-sync python -m pytest bench/cuts/tests -q -p no:cacheprovider --no-cov

# Build GReaT's own environment in bench/great/.venv from the hashed bench/great/requirements.txt
# (ADR research/language-model-comparators). Not part of the gate; it installs outside the lock
# and leaves uv.lock and .venv untouched. It builds on uv's managed Python (require-managed).
great-env:
	$(call require-managed,great)
	uv venv --allow-existing --managed-python --python 3.12 bench/great/.venv
	uv pip sync --python bench/great/.venv/bin/python --require-hashes --only-binary :all: bench/great/requirements.txt

# Fine-tune GReaT for real, epochs cut, on a small split through bench/great/fit.py on CUDA
# (docs/DEVELOPMENT.md, Benchmark environments). Not part of the gate; needs make great-env and
# fetches GPT-2 medium's pinned files into data/.
great-test:
	@test -x bench/great/.venv/bin/python || { echo "great-test: no bench/great/.venv; run make great-env" >&2; exit 2; }
	uv run --no-sync python -m pytest bench/great/tests -q -p no:cacheprovider --no-cov

# Build REaLTabFormer's own environment in bench/realtabformer/.venv from the hashed
# bench/realtabformer/requirements.txt (ADR research/language-model-comparators). Not part of the
# gate; it installs outside the lock and leaves uv.lock and .venv untouched. It builds on uv's
# managed Python (require-managed).
realtabformer-env:
	$(call require-managed,realtabformer)
	uv venv --allow-existing --managed-python --python 3.12 bench/realtabformer/.venv
	uv pip sync --python bench/realtabformer/.venv/bin/python --require-hashes --only-binary :all: bench/realtabformer/requirements.txt

# Train REaLTabFormer for real, epochs cut, on a small split through bench/realtabformer/fit.py
# on CUDA (docs/DEVELOPMENT.md, Benchmark environments). Not part of the gate; needs
# make realtabformer-env.
realtabformer-test:
	@test -x bench/realtabformer/.venv/bin/python || { echo "realtabformer-test: no bench/realtabformer/.venv; run make realtabformer-env" >&2; exit 2; }
	uv run --no-sync python -m pytest bench/realtabformer/tests -q -p no:cacheprovider --no-cov

# The whole gate, ordered by what invalidates what and then by cost (docs/DEVELOPMENT.md).
check: rebased synced lint sizes typecheck test rebased-final
