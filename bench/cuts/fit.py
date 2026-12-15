"""Fit CuTS once under K's constraints, then serve each stratum's draws by rejection sampling.

CuTS comes from `eth-sri/cuts` at the commit `upstream.lock` names, cloned into `upstream/` by
`make cuts-env`. Its synthesizer takes a dataset only from its own table of four, so `fit.py`
builds the frame as a dataset of upstream's `BaseDataset` from `schema.json`: each categorical
feature's domain is its codes as strings, each numeric feature continuous, which CuTS buckets in
32 over the training range, and the binary label last, one bit set at its higher code. The
dataset's test split, which the fit never reads, is the training split again. A subclass of
upstream's `CuTS` sets what its constructor sets but for the table look-up, and keeps its models
in the work directory. Its denoiser runs at the class's defaults but for the spec's epochs, its
default epochs written out (`base_model_epochs`, `finetuning_epochs`).

The constraint program is K's: one `ROW CONSTRAINT` per mapped field and one `IMPLICATION` per
`is_a` pair of mapped concepts, as `bko.baselines.cuts_constraints` writes them into the spec's
parameters, each at CuTS's default weight. The fit trains the base model, then fine-tunes it on
the program. A draw given a stratum asks upstream's `generate_data_with_rejection_sampling` for
its rows under the stratum's conditions as row constraints beside K's; a frame other than the
program's is refused. It imports no `bko` (ADR `tooling/out-of-lock-comparator-arms`; ADR
`research/modern-comparators`).
"""

from __future__ import annotations

import importlib
import json
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
UPSTREAM = HERE / "upstream"
NO_CUDA = 1
"""`--probe`'s exit status when torch sees no CUDA device."""

DERIVED = ":(exclude,glob)**/__pycache__/**"
"""The bytecode Python writes beside the upstream sources it imports, which `_commit` ignores."""

MAX_TRIALS = 1000
"""Rejection sampling's rounds per draw, upstream's default."""

KINDS = ("frame", "row_constraints", "implications")
"""The parameters `bko.baselines.cuts_constraints` adds, which every CuTS fit needs."""


def main(argv: list[str] | None = None) -> int:
    """Probe for CUDA, or fit on `--train`, write the provenance file, and serve draws."""
    sys.path.insert(0, str(HERE.parent / "common"))
    fit_script = importlib.import_module("fit_script")
    args = fit_script.parser(__doc__).parse_args(argv)
    torch = importlib.import_module("torch")
    if args.probe:
        return 0 if torch.cuda.is_available() else NO_CUDA
    commit = _commit()
    sys.path.insert(1, str(UPSTREAM))
    session = importlib.import_module("session")
    np = importlib.import_module("numpy")
    pd = importlib.import_module("pandas")
    schema = json.loads(Path(args.schema).read_text(encoding="utf-8"))
    parameters = json.loads(Path(args.parameters).read_text(encoding="utf-8"))["parameters"]
    _check(parameters, schema)
    features = _features(schema)
    train = pd.read_csv(args.train)
    fit_script.deterministic(torch, np, args.seed)
    dataset = _dataset_class()(schema["frame"], features, schema["label"], train, args.device)
    knowledge = _lines(parameters)
    synthesizer = _synthesizer_class()(
        _program(schema["frame"], knowledge),
        dataset,
        {name: parameters[name] for name in ("base_model_epochs", "finetuning_epochs")},
        str(Path(args.work).resolve() / "cuts-models"),
        args.seed,
        args.device,
    )

    def fit() -> None:
        _progress("fitting the base model, then fine-tuning on K's program")
        synthesizer.fit(verbose=False, save=False)
        _progress("fitted")

    def draw_given(rows: int, out: Path, given: Mapping[str, Mapping[str, list[float]]]) -> None:
        conditions = [
            ("ROW CONSTRAINT", _condition(name, c, features)) for name, c in given.items()
        ]
        _drawn(synthesizer, rows, _program(schema["frame"], [*conditions, *knowledge]), out, schema)

    def draw(rows: int, out: Path) -> None:
        _drawn(synthesizer, rows, _program(schema["frame"], knowledge), out, schema)

    fit_script.write_provenance(
        Path(args.provenance),
        device=args.device,
        implementation=f"CuTS {commit}, dataset and constructor from schema.json by fit.py",
        packages=("torch", "numpy", "pandas", "scikit-learn", "xgboost", "pyparsing"),
        torch=torch,
    )
    return session.serve(fit, draw, draw_given=draw_given)


def _check(parameters: Mapping[str, Any], schema: Mapping[str, Any]) -> None:
    """Refuse parameters without K's constraints, or with another frame's.

    Raises:
        SystemExit: If a parameter of `KINDS` is missing, or `frame` is not the schema's.
    """
    missing = [kind for kind in KINDS if kind not in parameters]
    if missing:
        msg = f"cuts needs K's constraints; the parameters lack {missing}"
        raise SystemExit(msg)
    if parameters["frame"] != schema["frame"]:
        msg = f"the constraints are {parameters['frame']}'s, not {schema['frame']}'s"
        raise SystemExit(msg)


def _features(schema: Mapping[str, Any]) -> dict[str, list[str] | None]:
    """Each column's CuTS domain, the label last: codes as strings, or None for a numeric one.

    Raises:
        SystemExit: If the label has other than two codes.
    """
    label = schema["label"]
    columns = [c for c in schema["columns"] if c["name"] != label]
    columns += [c for c in schema["columns"] if c["name"] == label]
    if len(columns[-1]["codes"]) != 2:
        msg = f"cuts needs a binary label; {label} has codes {columns[-1]['codes']}"
        raise SystemExit(msg)
    return {
        c["name"]: [str(code) for code in c["codes"]] if "codes" in c else None for c in columns
    }


def _lines(parameters: Mapping[str, Any]) -> list[tuple[str, str]]:
    """K's program lines from the parameters, each with its command type."""
    rows = [("ROW CONSTRAINT", line) for line in parameters["row_constraints"]]
    return [*rows, *(("IMPLICATION", line) for line in parameters["implications"])]


def _program(name: str, lines: Sequence[tuple[str, str]]) -> str:
    """A CuTS program over the dataset `name` that enforces each of `lines`."""
    body = "".join(f"    ENFORCE: {kind}: {line};\n" for kind, line in lines)
    return f"SYNTHESIZE: {name};\n{body}END;\n"


def _condition(
    name: str, condition: Mapping[str, list[float]], features: Mapping[str, list[str] | None]
) -> str:
    """A stratum's condition on `name` as a CuTS row constraint.

    A code set is `name in {codes}`, one code `name == code`, and a range
    `name >= low AND name <= high`; a categorical code is written as its domain string.
    """
    [(kind, values)] = condition.items()
    if kind == "range":
        low, high = values
        return f"{name} >= {low} AND {name} <= {high}"
    codes = [_code(value) if features[name] is not None else str(value) for value in values]
    if len(codes) == 1:
        return f"{name} == {codes[0]}"
    return f"({' OR '.join(f'{name} == {code}' for code in codes)})"


def _code(value: float) -> str:
    """A categorical code as its domain string: the integer it is."""
    return str(int(value))


def _drawn(synthesizer: Any, rows: int, program: str, out: Path, schema: Mapping[str, Any]) -> None:
    """Write `rows` records sampled under `program` to `out` in the schema's columns and codes.

    At least two rows are sampled, as the denoiser's batch normalization needs, and the first
    `rows` kept; rejection sampling may return fewer, once its trials are spent.
    """
    pd = importlib.import_module("pandas")
    columns = [column["name"] for column in schema["columns"]]
    if not rows:
        pd.DataFrame(columns=columns).to_csv(out, index=False)
        return
    dataset = synthesizer.dataset
    batch = synthesizer.generate_data_with_rejection_sampling(
        max(rows, 2), program, max_trials=MAX_TRIALS
    )[:rows]
    values = dataset.decode_full_one_hot_batch(batch, with_label=True, input_torch=True)
    frame = pd.DataFrame(values, columns=list(dataset.features)).loc[:, columns]
    for column in schema["columns"]:
        if "codes" in column:
            frame[column["name"]] = pd.to_numeric(frame[column["name"]].astype(str)).astype("int64")
        else:
            frame[column["name"]] = frame[column["name"]].astype("float64")
    frame.to_csv(out, index=False)


def _dataset_class() -> type:
    """A `BaseDataset` over a frame's training rows; it needs upstream on `sys.path`."""
    base = importlib.import_module("tabular_datasets.base_dataset").BaseDataset
    to_numeric = importlib.import_module("utils").to_numeric
    torch = importlib.import_module("torch")

    class Frame(base):
        def __init__(
            self,
            name: str,
            features: Mapping[str, list[str] | None],
            label: str,
            train: Any,
            device: str,
        ) -> None:
            super().__init__(name=name, device=device)
            self.features = dict(features)
            self.label = label
            self.single_bit_binary = False
            self.train_features = {k: v for k, v in self.features.items() if k != label}
            data = train.loc[:, list(self.features)].astype(object)
            for key, domain in self.features.items():
                if domain is not None:
                    data[key] = data[key].map(lambda value: str(int(value)))
            numeric = to_numeric(data.to_numpy(), self.features, label=label)
            x = torch.tensor(numeric[:, :-1]).to(device)
            y = torch.tensor(numeric[:, -1], dtype=torch.long).to(device)
            self.num_features = x.shape[1]
            self.Xtrain, self.Xtest = x, x.clone()
            self.ytrain, self.ytest = y, y.clone()
            self.train()
            self._calculate_mean_std()
            self._calculate_mins_maxs()
            self._calculate_categorical_feature_distributions_and_continuous_bounds()
            self.create_feature_domain_lists()

    return Frame


def _synthesizer_class() -> type:
    """Upstream's `CuTS`, built over a given dataset; it needs upstream on `sys.path`."""
    cuts = importlib.import_module("customizable_synthesizer").CuTS
    marginals = importlib.import_module("query").get_all_marginals
    np = importlib.import_module("numpy")

    class Synthesizer(cuts):
        def __init__(
            self,
            program: str,
            dataset: Any,
            denoiser_config: Mapping[str, Any],
            path: str,
            seed: int,
            device: str,
        ) -> None:
            """Set what `CuTS.__init__` sets, its dataset given rather than looked up by name."""
            self.device = device
            self.random_seed = seed
            self.workload = "all_three_with_labels"
            self.constraint_program = program
            self.denoiser_config = dict(denoiser_config)
            self.user_custom_functions = None
            self.dataset = dataset
            self.path = path
            names = marginals(list(dataset.features.keys()), 3, downward_closure=False)
            self.workload_marginal_names = [m for m in names if dataset.label in m]
            self.base_data = None
            self.parser = None
            self.compiler = None
            self.base_model = None
            self.measured_workload = None
            self.epsilon, self.delta = np.inf, 1e-9
            self.finetuned_model = None
            self.non_dp_constraints_present = False

    return Synthesizer


def _progress(line: str) -> None:
    """Write `line` to stderr at once, which the parent keeps in the fit's log."""
    sys.stderr.write(f"cuts: {line}\n")
    sys.stderr.flush()


def _commit() -> str:
    """The upstream checkout's commit, refused unless it is `upstream.lock`'s and the tree clean."""
    url, commit = (HERE / "upstream.lock").read_text(encoding="utf-8").split()
    head = _git("rev-parse", "HEAD")
    if head != commit:
        msg = f"{UPSTREAM} is at {head}, not {commit}; run make cuts-env"
        raise SystemExit(msg)
    changed = _git("status", "--porcelain", "--untracked-files=all", "--", ".", DERIVED)
    if changed:
        msg = f"{UPSTREAM} holds files its commit does not:\n{changed}\nrun make cuts-env"
        raise SystemExit(msg)
    return f"{url}@{commit}"


def _git(*argv: str) -> str:
    """`git -C upstream <argv>`'s stripped stdout; its failure ends the script."""
    done = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        ["git", "-C", str(UPSTREAM), *argv],  # ruff: ignore[start-process-with-partial-path]
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        msg = f"git -C {UPSTREAM} {' '.join(argv)} exited {done.returncode}: {done.stderr}"
        raise SystemExit(msg)
    return done.stdout.strip()


if __name__ == "__main__":
    sys.exit(main())
