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

Each draw is asked for a stratum by prompts, as `great_sample` asks: one prompt per asked row,
naming each given column as GReaT's training text does (`column is value`, joined by `, `, ending
in `,` so the last value is whole). A coded condition's value is its code; a band's value, or a
code set's, is drawn among the training values it admits by their training frequency, from one
generator seeded with the arm's seed. Where `great_sample` runs one `generate` per prompt, each
distinct prompt's rows are generated together, `BATCH` at a time, by the same sampling call. A
row that does not parse, holds a missing value, or holds a code outside its column's codes is
dropped before the file is written, and the count is returned for the `drawn` event. A draw with
no `given` takes GReaT's own `sample`. Generation runs to the longest training record's tokens
plus one per column. The provenance file, written once the fit ends, records the precision and
compilation the fit ran under, the generation length and the graphs torch compiled. It imports no
`bko` (ADR `tooling/out-of-lock-comparator-arms`; ADR `research/language-model-comparators`).
"""

from __future__ import annotations

import importlib
import json
import sys
from collections import Counter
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

BATCH = 100
"""Rows generated at once for one prompt: GReaT's own `sample` batch, its `k`, by default."""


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
    model = _untrained(args.weights, Path(args.work).resolve(), parameters, args.seed)
    length = _max_length(model.tokenizer, train)
    rng = np.random.default_rng(args.seed)

    def fit() -> None:
        _progress(f"fine-tuning GPT-2 medium for {parameters['epochs']} epochs")
        model.fit(train)
        graphs = _compiled_graphs(importlib.import_module("torch._dynamo.utils"))
        _progress(f"fitted; torch compiled {graphs} graphs; generating up to {length} tokens a row")
        fit_script.write_provenance(
            Path(args.provenance),
            device=args.device,
            implementation=(
                f"GReaT be-great {metadata.version('be-great')}, GPT-2 medium from local files, "
                "strata asked by prompts built by fit.py, each prompt's rows generated in batches"
            ),
            packages=("be-great", "transformers", "torch", "numpy", "pandas"),
            torch=torch,
            settings={
                "bf16": True,
                "torch_compile": True,
                "compiled_graphs": graphs,
                "max_length": length,
            },
        )

    def written(frame: Any, rows: int, out: Path, unasked: int = 0) -> int:
        return fit_script.written(
            frame, rows=rows, out=out, schema=schema, pd=pd, tool="great", unasked=unasked
        )

    def draw_given(rows: int, out: Path, given: Mapping[str, Mapping[str, list[float]]]) -> int:
        prompts = [
            f"{_text(row)}," for row in fit_script.given_values(given, train, rows, rng, "great")
        ]
        if not prompts:
            return written(pd.DataFrame(columns=columns), rows, out, unasked=rows)
        settings = {"temperature": parameters["temperature"], "max_length": length}
        frame = _generated(model, prompts, settings, args.device, fit_script)
        return written(frame, rows, out)

    def draw(rows: int, out: Path) -> int:
        if not rows:
            return written(pd.DataFrame(columns=columns), rows, out)
        frame = model.sample(
            rows, temperature=parameters["temperature"], max_length=length, device=args.device
        )
        return written(frame, rows, out)

    return session.serve(fit, draw, draw_given=draw_given)


def _untrained(weights: Sequence[str], work: Path, parameters: Mapping[str, Any], seed: int) -> Any:
    """GReaT over GPT-2 medium's local files, set to fine-tune at `parameters` under `work`.

    Its Trainer takes the arm's seed, saves no checkpoint, trains under bf16 autocast and compiles
    the model with `torch.compile` (ADR `research/language-model-comparators`).
    """
    great = importlib.import_module("be_great.great")
    _offline(great)
    return great.GReaT(
        str(_model_directory(weights, work / "gpt2-medium")),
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


def _model_directory(weights: Sequence[str], directory: Path) -> Path:
    """Link each weights file into `directory` under its own name, and return the directory.

    Raises:
        SystemExit: If the files are not exactly `FILES`, or `directory` already exists, as it
            does when a fit's work directory is reused.
    """
    paths = {Path(path).name: Path(path).resolve() for path in weights}
    if sorted(paths) != sorted(FILES) or len(weights) != len(FILES):
        msg = f"great needs GPT-2 medium's files {list(FILES)}; given {sorted(paths)}"
        raise SystemExit(msg)
    try:
        directory.mkdir(parents=True)
    except FileExistsError:
        msg = f"great: {directory} exists; each fit needs a work directory of its own"
        raise SystemExit(msg) from None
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


def _offline(great: Any) -> None:
    """Point GReaT's tokenizer and model loads at local files; the model's at safetensors.

    `be_great.great` is the one module of the package that loads either; the model keeps GPT-2's
    own layers: transformers 5 otherwise swaps its activation for a kernel fetched from the hub.
    """
    great.AutoTokenizer = _Local(great.AutoTokenizer)
    great.AutoModelForCausalLM = _Local(
        great.AutoModelForCausalLM, use_safetensors=True, use_kernels=False
    )


def _text(row: Mapping[str, Any]) -> str:
    """`row` as GReaT's training text writes it: `column is value`, joined by `, `."""
    return ", ".join(f"{name} is {str(value).strip()}" for name, value in row.items())


def _max_length(tokenizer: Any, train: Any) -> int:
    """The longest training record's tokens, plus one per column for another column order."""
    rows = train.to_dict(orient="records")
    return max(len(tokenizer(_text(row))["input_ids"]) for row in rows) + len(train.columns)


def _compiled_graphs(utils: Any) -> int:
    """The graphs torch's compiler has captured in this process, from `torch._dynamo.utils`."""
    return int(utils.counters["stats"]["unique_graphs"])


def _generated(
    model: Any, prompts: Sequence[str], settings: Mapping[str, Any], device: str, fit_script: Any
) -> Any:
    """GReaT's rows continuing `prompts`, as `great_sample` writes them, each prompt's together.

    `great_sample` runs one `generate` per prompt; here each distinct prompt's rows are generated
    `BATCH` at a time, every one sampled as `great_sample` samples it, then decoded and parsed by
    GReaT's own `great_utils`. Rows come back grouped by prompt, in each prompt's first-asked order.
    """
    torch = importlib.import_module("torch")
    utils = importlib.import_module("be_great.great_utils")
    model._resolve_device(device)
    pad = model.tokenizer.pad_token_id
    texts: list[str] = []
    counts = Counter(prompts)
    ticker = fit_script.Ticker("great")
    for done, (prompt, count) in enumerate(counts.items(), start=1):
        start = torch.tensor(model.tokenizer(prompt)["input_ids"]).to(model.device)
        for first in range(0, count, BATCH):
            ids = start.unsqueeze(0).repeat(min(BATCH, count - first), 1)
            tokens = model.model.generate(
                input_ids=ids,
                attention_mask=(ids != pad).long(),
                max_length=settings["max_length"],
                do_sample=True,
                temperature=settings["temperature"],
                pad_token_id=pad,
            )
            texts.extend(utils._convert_tokens_to_text(list(tokens), model.tokenizer))
        ticker.tick(
            f"generated {len(texts)} of {len(prompts)} rows, {done} of {len(counts)} prompts"
        )
    return utils._convert_text_to_tabular_data(texts, model.columns)


def _progress(line: str) -> None:
    """Write `line` to stderr through `fit_script.progress`; `main` puts it on `sys.path`."""
    importlib.import_module("fit_script").progress("great", line)


if __name__ == "__main__":
    sys.exit(main())
