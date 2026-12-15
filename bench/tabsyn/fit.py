"""Fit TabSyn once, then serve draws through `bench/common/session.py`.

TabSyn comes from `amazon-science/tabsyn` at the commit `upstream.lock` names, cloned into
`upstream/` by `make tabsyn-env`. Its scripts read `data/<name>/` and write their checkpoints
beside their own sources, so `fit.py` copies `tabsyn/`, `src/` and `utils_train.py` into the work
directory and runs there, its inputs read and its paths resolved first; the checkout stays clean.
As upstream's `process_dataset.py` does, the training split gives a selection split, a seeded
tenth carved from it and drawn again until the rest holds every category; the VAE keeps its best
model on that tenth, and both models train on the rest. The VAE runs, then the diffusion model,
at the spec's epochs, the authors' own (`vae_epochs`, `diffusion_epochs`), and each draw takes
the spec's `steps`.

What `fit.py` changes of the run, each named in the provenance file's `implementation`:
`zero/` stands in for `libzero`, which needs Python below 3.12, for the four calls upstream's
`src` imports it for; `ReduceLROnPlateau` drops `verbose`, which torch no longer takes; each
`DataLoader` runs with no worker processes; `tqdm`'s bars are silent, the VAE's per-epoch lines
kept and the diffusion's loss written every `EVERY` epochs; the epoch loops stop at the spec's
epochs; and the selection split above stands in for upstream's test split (`CHANGES`).
Categorical values and the label are passed as strings, as upstream's datasets hold them. It
imports no `bko` (ADR `tooling/out-of-lock-comparator-arms`; ADR `research/modern-comparators`).
"""

from __future__ import annotations

import builtins
import importlib
import itertools
import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any


HERE = Path(__file__).resolve().parent
UPSTREAM = HERE / "upstream"
NO_CUDA = 1
"""`--probe`'s exit status when torch sees no CUDA device."""

SOURCES = ("tabsyn", "src", "utils_train.py")
"""What `fit.py` copies of the checkout into the work directory and imports from there."""

SELECTION = 0.1
"""The share of the training split carved off for the VAE's model selection."""

ATTEMPTS = 1000
"""How many seeded selection splits are tried before the fit gives up on one holding every code."""

NAME = "frame"
"""The dataset name upstream's scripts read `data/<name>/` and write `ckpt/<name>/` under."""

EVERY = 100
"""How many diffusion epochs pass between two progress lines; the first and last are written too."""

CHANGES = (
    "zero shim, ReduceLROnPlateau without verbose, DataLoader num_workers=0, "
    "tqdm bars silent with diffusion progress lines, epochs from parameters, "
    "seeded selection split from the training rows"
)
"""Each departure from the published run, as the provenance file's `implementation` names it."""


def main(argv: list[str] | None = None) -> int:
    """Probe for CUDA, or fit on `--train`, write the provenance file, and serve draws."""
    sys.path.insert(0, str(HERE.parent / "common"))
    fit_script = importlib.import_module("fit_script")
    args = fit_script.parser(__doc__).parse_args(argv)
    torch = importlib.import_module("torch")
    if args.probe:
        return 0 if fit_script.cuda_seen(torch, "tabsyn") else NO_CUDA
    commit = fit_script.upstream_commit(HERE, "tabsyn")
    np = importlib.import_module("numpy")
    pd = importlib.import_module("pandas")
    schema = json.loads(Path(args.schema).read_text(encoding="utf-8"))
    parameters = json.loads(Path(args.parameters).read_text(encoding="utf-8"))["parameters"]
    train = pd.read_csv(args.train).loc[:, [column["name"] for column in schema["columns"]]]
    provenance = Path(args.provenance).resolve()
    code = Path(args.work).resolve() / "tabsyn"
    _copy(code)
    sys.path[:0] = [str(HERE), str(code)]
    os.chdir(code)
    session = importlib.import_module("session")
    columns = _write_data(schema, train, args.seed, code / "data" / NAME, np)
    fit_script.deterministic(torch, np, args.seed)
    device = args.device
    model: dict[str, Any] = {}

    def fit() -> None:
        vae = _patched("tabsyn.vae.main", parameters["vae_epochs"], torch, 0)
        vae.main(
            SimpleNamespace(dataname=NAME, max_beta=1e-2, min_beta=1e-5, lambd=0.7, device=device)
        )
        diffusion = _patched("tabsyn.main", parameters["diffusion_epochs"], torch, EVERY)
        diffusion.main(SimpleNamespace(dataname=NAME, device=device))
        model.update(_loaded(device, torch))
        _progress("fitted")

    def draw(rows: int, out: Path) -> None:
        frame = _drawn(model, rows, parameters["steps"], device, torch) if rows else None
        _written(frame, schema, columns, out, pd)

    fit_script.write_provenance(
        provenance,
        device=device,
        implementation=f"TabSyn {commit}, {CHANGES}",
        packages=("torch", "numpy", "pandas", "scikit-learn", "scipy", "category-encoders"),
        torch=torch,
    )
    return session.serve(fit, draw)


def _copy(code: Path) -> None:
    """Copy `SOURCES` of the checkout into `code`, which must not exist yet."""
    code.mkdir(parents=True)
    for name in SOURCES:
        source = UPSTREAM / name
        if source.is_dir():
            shutil.copytree(source, code / name, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(source, code / name)


def _write_data(schema: dict[str, Any], train: Any, seed: int, folder: Path, np: Any) -> list[str]:
    """Write `train` as upstream's arrays and `info.json` into `folder`; return the column order.

    The numeric columns are float32 and the categorical ones and the label strings. The
    selection split is `SELECTION` of the rows, drawn from a generator seeded with the arm's seed
    and the attempt, again until the rest holds every value each categorical column and the label
    hold in `train`.

    Raises:
        SystemExit: If the frame has no numeric or no categorical feature, which upstream's
            preprocessing needs, or no split of `ATTEMPTS` holds every value.
    """
    columns = [column["name"] for column in schema["columns"]]
    kinds = {column["name"]: column["kind"] for column in schema["columns"]}
    numeric = [name for name in columns if kinds[name] in {"whole", "fractional"}]
    categorical = [name for name in columns if kinds[name] == "categorical"]
    label = schema["label"]
    if not numeric or not categorical:
        msg = f"tabsyn needs numeric and categorical features; {schema['frame']} lacks one"
        raise SystemExit(msg)
    selection, kept = _selection(train, [*categorical, label], seed, np)
    folder.mkdir(parents=True)
    for part, rows in (("train", kept), ("test", selection)):
        np.save(folder / f"X_num_{part}.npy", rows[numeric].to_numpy(dtype="float32"))
        np.save(folder / f"X_cat_{part}.npy", rows[categorical].astype(str).to_numpy(dtype=str))
        np.save(folder / f"y_{part}.npy", rows[[label]].astype(str).to_numpy(dtype=str))
    num_idx = [columns.index(name) for name in numeric]
    cat_idx = [columns.index(name) for name in categorical]
    target_idx = [columns.index(label)]
    mapping = {index: at for at, index in enumerate([*num_idx, *cat_idx, *target_idx])}
    info = {
        "name": NAME,
        "task_type": "binclass",
        "n_classes": 2,
        "num_col_idx": num_idx,
        "cat_col_idx": cat_idx,
        "target_col_idx": target_idx,
        "idx_mapping": {str(i): mapping[i] for i in range(len(columns))},
        "idx_name_mapping": {str(i): name for i, name in enumerate(columns)},
    }
    (folder / "info.json").write_text(json.dumps(info), encoding="utf-8")
    return columns


def _selection(train: Any, coded: list[str], seed: int, np: Any) -> tuple[Any, Any]:
    """The selection rows and the rest, the rest holding every value of each `coded` column.

    A missing value is not a value here, so a column with one compares by the values it holds.
    """
    size = max(1, round(SELECTION * len(train)))
    for attempt in range(ATTEMPTS):
        order = np.random.default_rng([seed, attempt]).permutation(len(train))
        selection, kept = train.iloc[order[:size]], train.iloc[order[size:]]
        if all(set(kept[name].dropna()) == set(train[name].dropna()) for name in coded):
            return selection, kept
    msg = f"no selection split of {ATTEMPTS} leaves every code in the training rows"
    raise SystemExit(msg)


def _patched(name: str, epochs: int, torch: Any, every: int) -> Any:
    """Upstream's module `name`, its loop, scheduler, loader and bars changed as the docstring says.

    The module's own `range` is replaced by one that stops at `epochs`, so the epoch loop, its
    only call of `range`, runs at most `epochs` times; a stderr line says so. Its bar writes the
    last loss every `every` epochs, or never when `every` is 0 (`_quiet`).
    """
    _progress(f"{name}: training, at most {epochs} epochs")
    module = importlib.import_module(name)
    loader = torch.utils.data.DataLoader
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau

    def capped(stop: int, *rest: int) -> range:
        return builtins.range(stop, *rest) if rest else builtins.range(min(stop, epochs))

    def scheduler(*args: Any, verbose: bool = False, **kwargs: Any) -> Any:
        del verbose
        return plateau(*args, **kwargs)

    def data_loader(*args: Any, num_workers: int = 0, **kwargs: Any) -> Any:
        del num_workers
        return loader(*args, num_workers=0, **kwargs)

    module.range = capped
    module.ReduceLROnPlateau = scheduler
    module.DataLoader = data_loader
    module.tqdm = _quiet(name, epochs, every)
    return module


def _quiet(name: str, epochs: int, every: int) -> type:
    """`tqdm` without its bar, one bar per epoch, writing the last postfix every `every` epochs.

    The first epoch's and the `epochs`th's are written too; `every` 0 writes none.
    """
    passes = itertools.count(1)

    class Quiet:
        def __init__(self, iterable: Any, **_: Any) -> None:
            self.iterable = iterable
            self.postfix: dict[str, Any] = {}

        def __iter__(self) -> Any:
            yield from self.iterable
            done = next(passes)
            if every and (done == 1 or done % every == 0 or done == epochs):
                shown = ", ".join(f"{key} {value}" for key, value in self.postfix.items())
                _progress(f"{name}: epoch {done} of at most {epochs}, {shown}")

        def set_description(self, *_: Any, **__: Any) -> None:
            """Ignore the bar's description."""

        def set_postfix(self, values: dict[str, Any] | None = None, **more: Any) -> None:
            """Keep the bar's postfix for the next progress line."""
            self.postfix = {**(values or {}), **more}

    return Quiet


def _loaded(device: str, torch: Any) -> dict[str, Any]:
    """The trained diffusion model, the latents' mean and dimension, and the decoding.

    They are loaded as upstream's `tabsyn/sample.py` loads them.
    """
    latent = importlib.import_module("tabsyn.latent_utils")
    networks = importlib.import_module("tabsyn.model")
    train_z, _, _, ckpt_path, info, num_inverse, cat_inverse = latent.get_input_generate(
        SimpleNamespace(dataname=NAME, device=device)
    )
    dim = train_z.shape[1]
    denoise = networks.MLPDiffusion(dim, 1024).to(device)
    net = networks.Model(denoise_fn=denoise, hid_dim=dim).to(device)
    net.load_state_dict(torch.load(f"{ckpt_path}/model.pt", map_location=device))
    net.eval()
    return {
        "net": net,
        "mean": train_z.mean(0),
        "dim": dim,
        "info": info,
        "num_inverse": num_inverse,
        "cat_inverse": cat_inverse,
    }


def _drawn(model: dict[str, Any], rows: int, steps: int, device: str, torch: Any) -> Any:
    """`rows` records sampled as `tabsyn/sample.py` samples them, named by column index."""
    latent = importlib.import_module("tabsyn.latent_utils")
    diffusion = importlib.import_module("tabsyn.diffusion_utils")
    with torch.no_grad():
        values = diffusion.sample(
            model["net"].denoise_fn_D, rows, model["dim"], num_steps=steps, device=device
        )
        values = values * 2 + model["mean"].to(device)
    data = values.float().cpu().numpy()
    info = model["info"]
    num, cat, target = latent.split_num_cat_target(
        data, info, model["num_inverse"], model["cat_inverse"], device
    )
    return latent.recover_data(num, cat, target, info)


def _written(frame: Any, schema: dict[str, Any], columns: list[str], out: Path, pd: Any) -> None:
    """Write `frame`'s rows under the frame's column names, codes and the label as integers."""
    if frame is None:
        pd.DataFrame(columns=columns).to_csv(out, index=False)
        return
    frame = frame.rename(columns=dict(enumerate(columns))).loc[:, columns]
    for column in schema["columns"]:
        if column["kind"] in {"categorical", "label"}:
            frame[column["name"]] = pd.to_numeric(frame[column["name"]].astype(str)).astype("int64")
        else:
            frame[column["name"]] = frame[column["name"]].astype("float64")
    frame.to_csv(out, index=False)


def _progress(line: str) -> None:
    """Write `line` to stderr through `fit_script.progress`; `main` puts it on `sys.path`."""
    importlib.import_module("fit_script").progress("tabsyn", line)


if __name__ == "__main__":
    sys.exit(main())
