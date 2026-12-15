"""Fine-tune GReaT once on GPT-2 medium's pinned files, then serve each stratum's draws by prompts.

GReaT comes from the wheel `be-great==0.0.14`. Its base model is GPT-2 medium: the parent passes
each of the seven pinned files it verified as a `--weights` path, `fit.py` links them by file name
into one model directory, and GReaT's tokenizer and model load from it with
`local_files_only=True`, the model with `use_safetensors=True` and `use_kernels=False`, so no hub
request is made and no layer is swapped for a hub kernel. The fit runs at the spec's epochs, batch
size and learning rate with no `eval_data`, the Trainer seeded with the arm's seed and saving no
checkpoint, which changes no weight the fit ends with. It trains under bf16 autocast, TF32 and
`torch.compile`, which needs a Python with its headers: `make great-env` builds on uv's managed
Python.

Each draw is asked for a stratum through `great_sample`: one prompt per asked row, naming each
given column as GReaT's training text does (`column is value`, joined by `, `, ending in `,` so
the last value is whole). A coded condition's value is its code; a band's value, or a code set's,
is drawn among the training values it admits by their training frequency, from one generator
seeded with the arm's seed. A row that does not parse, holds a missing value, or holds a code
outside its column's codes is dropped before the file is written, and the count is returned for
the `drawn` event, with any asked row no prompt was built for. A draw with no `given` takes GReaT's
own `sample`. Generation runs to the longest training record's tokens plus one per column. It
imports no `bko` (ADR `tooling/out-of-lock-comparator-arms`; ADR
`research/language-model-comparators`).
"""

from __future__ import annotations

import importlib
import json
import sys
from collections.abc import Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
NO_CUDA = 1
"""`--probe`'s exit status when torch sees no CUDA device."""

FILES = (
    "config.json",
    "generation_config.json",
    "merges.txt",
    "vocab.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors",
)
"""The files GReaT's load reads from GPT-2 medium, each passed as one `--weights` path."""


def main(argv: list[str] | None = None) -> int:
    """Probe for CUDA, or fine-tune on `--train`, write the provenance file, and serve draws."""
    sys.path.insert(0, str(HERE.parent / "common"))
    fit_script = importlib.import_module("fit_script")
    args = fit_script.parser(__doc__).parse_args(argv)
    torch = importlib.import_module("torch")
    if args.probe:
        return 0 if fit_script.cuda_seen(torch, "great") else NO_CUDA
    session = importlib.import_module("session")
    pd = importlib.import_module("pandas")
    np = importlib.import_module("numpy")
    schema = json.loads(Path(args.schema).read_text(encoding="utf-8"))
    parameters = json.loads(Path(args.parameters).read_text(encoding="utf-8"))["parameters"]
    columns = [column["name"] for column in schema["columns"]]
    train = pd.read_csv(args.train).loc[:, columns]
    fit_script.deterministic(torch, np, args.seed)
    model = untrained(args.weights, Path(args.work).resolve(), parameters, args.seed)
    rng = np.random.default_rng(args.seed)
    state: dict[str, int] = {}

    def fit() -> None:
        _progress(f"fine-tuning GPT-2 medium for {parameters['epochs']} epochs")
        model.fit(train)
        state["max_length"] = max_length(model.tokenizer, train)
        _progress(f"fitted; generating up to {state['max_length']} tokens per row")

    def written(frame: Any, rows: int, out: Path) -> int:
        """Write `frame`'s rows, less the dropped, to `out`; return the rows asked and not kept."""
        kept, _ = clean(frame, schema, pd)
        kept = kept.head(rows)
        kept.to_csv(out, index=False)
        return rows - len(kept)

    def draw_given(rows: int, out: Path, given: Mapping[str, Mapping[str, list[float]]]) -> int:
        prompts = prompts_for(given, train, rows, rng)
        if not prompts:
            return written(pd.DataFrame(columns=columns), rows, out)
        frame = model.great_sample(
            prompts,
            temperature=parameters["temperature"],
            max_length=state["max_length"],
            device=args.device,
        )
        return written(frame, rows, out)

    def draw(rows: int, out: Path) -> int:
        if not rows:
            return written(pd.DataFrame(columns=columns), rows, out)
        frame = model.sample(
            rows,
            temperature=parameters["temperature"],
            max_length=state["max_length"],
            device=args.device,
        )
        return written(frame, rows, out)

    fit_script.write_provenance(
        Path(args.provenance),
        device=args.device,
        implementation=(
            f"GReaT be-great {metadata.version('be-great')}, GPT-2 medium from local files, "
            "strata asked by great_sample prompts built by fit.py"
        ),
        packages=("be-great", "transformers", "torch", "numpy", "pandas"),
        torch=torch,
    )
    return session.serve(fit, draw, draw_given=draw_given)


def untrained(weights: Sequence[str], work: Path, parameters: Mapping[str, Any], seed: int) -> Any:
    """GReaT over GPT-2 medium's local files, set to fine-tune at `parameters` under `work`.

    Its Trainer takes the arm's seed, saves no checkpoint, trains under bf16 autocast and compiles
    the model with `torch.compile` (ADR `research/language-model-comparators`).
    """
    great = importlib.import_module("be_great.great")
    offline(great)
    return great.GReaT(
        str(model_directory(weights, work / "gpt2-medium")),
        experiment_dir=str(work / "great"),
        epochs=parameters["epochs"],
        batch_size=parameters["batch_size"],
        learning_rate=parameters["learning_rate"],
        seed=seed,
        data_seed=seed,
        save_strategy="no",
        bf16=True,
        torch_compile=True,
    )


def model_directory(weights: Sequence[str], directory: Path) -> Path:
    """Link each weights file into `directory` under its own name, and return the directory.

    Raises:
        SystemExit: If the files are not exactly `FILES`.
    """
    paths = {Path(path).name: Path(path).resolve() for path in weights}
    if sorted(paths) != sorted(FILES) or len(weights) != len(FILES):
        msg = f"great needs GPT-2 medium's files {list(FILES)}; given {sorted(paths)}"
        raise SystemExit(msg)
    directory.mkdir(parents=True)
    for name, path in paths.items():
        (directory / name).symlink_to(path)
    return directory


class _Local:
    """An `Auto*` class whose `from_pretrained` reads local files only, with fixed flags."""

    def __init__(self, auto: Any, **flags: object) -> None:
        self.auto, self.flags = auto, flags

    def from_pretrained(self, name: str, **kwargs: object) -> Any:
        """The `auto` class's load of `name` from local files, with this one's flags."""
        return self.auto.from_pretrained(name, local_files_only=True, **self.flags, **kwargs)


def offline(great: Any) -> None:
    """Point GReaT's tokenizer and model loads at local files; the model's at safetensors.

    The model keeps GPT-2's own layers: transformers 5 otherwise swaps its activation for a kernel
    fetched from the hub.
    """
    great.AutoTokenizer = _Local(great.AutoTokenizer)
    great.AutoModelForCausalLM = _Local(
        great.AutoModelForCausalLM, use_safetensors=True, use_kernels=False
    )


def text(row: Mapping[str, Any]) -> str:
    """`row` as GReaT's training text writes it: `column is value`, joined by `, `."""
    return ", ".join(f"{name} is {str(value).strip()}" for name, value in row.items())


def max_length(tokenizer: Any, train: Any) -> int:
    """The longest training record's tokens, plus one per column for another column order."""
    rows = train.to_dict(orient="records")
    return max(len(tokenizer(text(row))["input_ids"]) for row in rows) + len(train.columns)


def admitted(values: Any, condition: Mapping[str, list[float]]) -> Any:
    """The training `values` a condition admits: those in its codes, or within its range."""
    [(kind, bounds)] = condition.items()
    if kind == "range":
        low, high = bounds
        return values[(values >= low) & (values <= high)]
    return values[values.isin(bounds)]


def prompts_for(
    given: Mapping[str, Mapping[str, list[float]]], train: Any, rows: int, rng: Any
) -> list[str]:
    """One prompt per asked row, naming each given column with a value it admits.

    Each value is drawn among the training values the condition admits, by their training
    frequency, as written in the training text. No prompt is built when a condition admits no
    training value, since GReaT has never read one there.
    """
    choices: dict[str, Any] = {}
    for name, condition in given.items():
        values = admitted(train[name], condition)
        if values.empty:
            return []
        choices[name] = values.to_numpy()
    prompts = []
    for _ in range(rows):
        row = {name: scalar(values[rng.integers(len(values))]) for name, values in choices.items()}
        prompts.append(f"{text(row)},")
    return prompts


def clean(frame: Any, schema: Mapping[str, Any], pd: Any) -> tuple[Any, int]:
    """`frame`'s rows that parse into the schema's columns and codes, and the count dropped.

    A row is dropped when a value is not a number, is missing, or is outside its column's codes.
    """
    columns = [column["name"] for column in schema["columns"]]
    found = frame.reindex(columns=columns)
    values = found.apply(lambda column: pd.to_numeric(column, errors="coerce"))
    keep = values.notna().all(axis="columns")
    for column in schema["columns"]:
        if "codes" in column:
            keep &= values[column["name"]].isin(column["codes"])
    kept = values.loc[keep].reset_index(drop=True)
    for column in schema["columns"]:
        if "codes" in column:
            kept[column["name"]] = kept[column["name"]].astype("int64")
    return kept, int((~keep).sum())


def scalar(value: Any) -> Any:
    """`value` as the Python scalar its training text writes: NumPy's as `item()` gives it."""
    return value.item() if hasattr(value, "item") else value


def _progress(line: str) -> None:
    """Write `line` to stderr through `fit_script.progress`; `main` puts it on `sys.path`."""
    importlib.import_module("fit_script").progress("great", line)


if __name__ == "__main__":
    sys.exit(main())
