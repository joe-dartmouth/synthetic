"""Train REaLTabFormer once from scratch, then serve each stratum's draws through `seed_input`.

REaLTabFormer comes from the wheel `realtabformer==0.2.4`. Its tabular model is a GPT-2 of its
own configuration trained from scratch on the training rows, so no weights are loaded. It runs at
its defaults, the spec's parameters writing them out: `epochs`, `batch_size`, and its critic,
which every `n_critic` epochs draws from the model and compares it with training rows alone,
stopping after `n_critic_stop` rounds past its threshold. `train_size` stays 1, so no row is held
out of training. The Trainer is seeded with the arm's seed, as the package's `random_state` is,
and its periodic full saves are off, which changes no weight; every directory it writes is under
the fit's work directory.

REaLTabFormer conditions on a prefix of its columns, so the training frame puts the fields
`schema.json`'s `given` names first, in that order, then the frame's others. Each categorical
column and the label are its codes as strings, so they are categories to the package, and are
mapped back to codes after each draw. A draw given a stratum draws one value per given field for
each asked row, among the training values the condition admits by their training frequency, from
one generator seeded with the arm's seed, and asks `sample(n_samples=k, seed_input=...)` once per
distinct prefix. A prefix whose batches all come back invalid gives no row. A row holding a
missing value or a code outside its column's codes is dropped, and the rows asked and not written
are returned for the `drawn` event. It imports no `bko` (ADR `tooling/out-of-lock-comparator-arms`;
ADR `research/language-model-comparators`).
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


def main(argv: list[str] | None = None) -> int:
    """Probe for CUDA, or train on `--train`, write the provenance file, and serve draws."""
    sys.path.insert(0, str(HERE.parent / "common"))
    fit_script = importlib.import_module("fit_script")
    args = fit_script.parser(__doc__).parse_args(argv)
    torch = importlib.import_module("torch")
    if args.probe:
        return 0 if fit_script.cuda_seen(torch, "realtabformer") else NO_CUDA
    session = importlib.import_module("session")
    pd = importlib.import_module("pandas")
    np = importlib.import_module("numpy")
    schema = json.loads(Path(args.schema).read_text(encoding="utf-8"))
    parameters = json.loads(Path(args.parameters).read_text(encoding="utf-8"))["parameters"]
    work = Path(args.work).resolve()
    train = pd.read_csv(args.train)
    frame = encoded(train, schema)
    widened(len(frame.columns))
    fit_script.deterministic(torch, np, args.seed)
    rng = np.random.default_rng(args.seed)
    state: dict[str, Any] = {}

    def fit() -> None:
        epochs, every = parameters["epochs"], parameters["n_critic"]
        _progress(f"training up to {epochs} epochs, the critic every {every}")
        state["model"] = trained(frame, parameters, args.seed, args.device, work)
        _progress("fitted")

    def written(drawn: Any, rows: int, out: Path) -> int:
        """Write `drawn`'s readable rows, at most `rows`, to `out`; return the rows not written."""
        kept = decoded(drawn, schema, pd).head(rows)
        kept.to_csv(out, index=False)
        return rows - len(kept)

    def draw_given(rows: int, out: Path, given: Mapping[str, Mapping[str, list[float]]]) -> int:
        parts = []
        for prefix, count in prefixes(given, frame, rows, rng).items():
            parts.append(sampled(state["model"], count, dict(prefix), args.device))
        drawn = pd.concat(parts) if parts else pd.DataFrame(columns=frame.columns)
        return written(drawn, rows, out)

    def draw(rows: int, out: Path) -> int:
        drawn = sampled(state["model"], rows, None, args.device) if rows else frame.head(0)
        return written(drawn, rows, out)

    fit_script.write_provenance(
        Path(args.provenance),
        device=args.device,
        implementation=(
            f"REaLTabFormer realtabformer {metadata.version('realtabformer')}, trained from "
            "scratch, strata asked by seed_input prefixes built by fit.py, seed encoding fixed by "
            "fit.py's widened"
        ),
        packages=("realtabformer", "transformers", "torch", "numpy", "pandas"),
        torch=torch,
    )
    return session.serve(fit, draw, draw_given=draw_given)


def order(schema: Mapping[str, Any]) -> list[str]:
    """The training frame's columns: the `given` fields first, in order, then the frame's others."""
    given = list(schema["given"])
    return [*given, *(c["name"] for c in schema["columns"] if c["name"] not in given)]


def encoded(train: Any, schema: Mapping[str, Any]) -> Any:
    """`train` in `order`'s columns, each coded column's codes as strings."""
    frame = train.loc[:, order(schema)].copy()
    for column in schema["columns"]:
        if "codes" in column:
            frame[column["name"]] = frame[column["name"]].astype("int64").astype(str)
    return frame


def trained(frame: Any, parameters: Mapping[str, Any], seed: int, device: str, work: Path) -> Any:
    """REaLTabFormer trained on `frame` alone at the spec's parameters, its files under `work`."""
    package = importlib.import_module("realtabformer")
    model = package.REaLTabFormer(
        model_type="tabular",
        checkpoints_dir=str(work / "rtf_checkpoints"),
        samples_save_dir=str(work / "rtf_samples"),
        full_save_dir=str(work / "rtf_full_save"),
        epochs=parameters["epochs"],
        batch_size=parameters["batch_size"],
        random_state=seed,
        train_size=1,
        seed=seed,
        report_to="none",
    )
    model.fit(
        frame,
        device=device,
        n_critic=parameters["n_critic"],
        n_critic_stop=parameters["n_critic_stop"],
        save_full_every_epoch=0,
        gen_kwargs={},
    )
    return model


PAD = "bko_pad_"
"""The name prefix of the empty columns `widened` adds to a seed, which no frame column holds."""


def widened(width: int) -> None:
    """Fix the package's seed encoding for a frame of `width` columns.

    `process_data` zero-fills each column's index to the digits of the frame's own column count,
    so a seed of fewer columns than the next power of ten below `width` is encoded under other
    column names, every one an unknown token. The sampler's `process_data` is replaced by one that
    pads the seed with empty categorical columns to `width`, encodes it with the package's own
    function and drops the padding, so each seed column is encoded as the training frame encodes it.
    """
    sampler = importlib.import_module("realtabformer.rtf_sampler")
    separator = importlib.import_module("realtabformer.data_utils").SPECIAL_COL_SEP
    package = sampler.process_data

    def process_data(df: Any, *args: Any, **kwargs: Any) -> tuple[Any, Any]:
        pads = {f"{PAD}{i}": "" for i in range(len(df.columns), width)}
        processed, data = package(df.assign(**pads), *args, **kwargs)
        keep = [c for c in processed.columns if c.split(separator)[-1] not in pads]
        return processed.loc[:, keep], data

    sampler.process_data = process_data


def admitted(values: Any, condition: Mapping[str, list[float]]) -> Any:
    """The training `values` a condition admits: those in its codes, or within its range."""
    [(kind, bounds)] = condition.items()
    if kind == "range":
        numbers = values.astype("float64")
        low, high = bounds
        return values[(numbers >= low) & (numbers <= high)]
    return values[values.astype("float64").isin(bounds)]


def prefixes(
    given: Mapping[str, Mapping[str, list[float]]], frame: Any, rows: int, rng: Any
) -> Counter[tuple[tuple[str, Any], ...]]:
    """How many asked rows each drawn prefix of given values takes.

    Each row's value of each given field is drawn among the training values its condition
    admits, by their training frequency. No prefix is drawn when a condition admits no training
    value, since the model has never read one there.
    """
    choices: dict[str, Any] = {}
    for name, condition in given.items():
        values = admitted(frame[name], condition)
        if values.empty:
            return Counter()
        choices[name] = values.to_numpy()
    drawn = (
        tuple((name, scalar(values[rng.integers(len(values))])) for name, values in choices.items())
        for _ in range(rows)
    )
    return Counter(drawn)


def sampled(model: Any, rows: int, seed_input: Mapping[str, Any] | None, device: str) -> Any:
    """`rows` rows sampled after `seed_input`; none when every batch comes back invalid."""
    errors = importlib.import_module("realtabformer.rtf_exceptions")
    pd = importlib.import_module("pandas")
    seed = None if seed_input is None else pd.DataFrame({k: [v] for k, v in seed_input.items()})
    try:
        return model.sample(n_samples=rows, seed_input=seed, device=device)
    except errors.SampleEmptyLimitError as exc:
        _progress(f"no valid row after {dict(seed_input or {})}: {exc}")
        return _empty(model)


def _empty(model: Any) -> Any:
    """An empty frame in the model's columns."""
    pd = importlib.import_module("pandas")
    return pd.DataFrame(columns=list(model.columns))


def decoded(drawn: Any, schema: Mapping[str, Any], pd: Any) -> Any:
    """`drawn`'s rows in the schema's columns and codes, less any missing or outside its codes."""
    columns: Sequence[str] = [column["name"] for column in schema["columns"]]
    found = drawn.reindex(columns=columns)
    values = found.apply(lambda column: pd.to_numeric(column, errors="coerce"))
    keep = values.notna().all(axis="columns")
    for column in schema["columns"]:
        if "codes" in column:
            keep &= values[column["name"]].isin(column["codes"])
    kept = values.loc[keep].reset_index(drop=True)
    for column in schema["columns"]:
        if "codes" in column:
            kept[column["name"]] = kept[column["name"]].astype("int64")
    return kept


def scalar(value: Any) -> Any:
    """`value` as the Python scalar its training text writes: NumPy's as `item()` gives it."""
    return value.item() if hasattr(value, "item") else value


def _progress(line: str) -> None:
    """Write `line` to stderr through `fit_script.progress`; `main` puts it on `sys.path`."""
    importlib.import_module("fit_script").progress("realtabformer", line)


if __name__ == "__main__":
    sys.exit(main())
