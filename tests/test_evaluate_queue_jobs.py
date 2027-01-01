"""The queue's job graph: a registered family's jobs, their flags, outputs, needs and weights."""

from __future__ import annotations

import contextlib
import io
from dataclasses import replace
from pathlib import Path

import pytest

from bko.evaluate.__main__ import parser
from bko.evaluate.errors import EvaluationError
from bko.evaluate.experiment import PAID_ARMS, Experiment, QuotaRule
from bko.evaluate.named_run import NamedRun
from bko.evaluate.named_runs import RUNS, wholes_of
from bko.evaluate.queue_jobs import READINGS, WIDTH, Job, Stage, plan, readings


BASE: NamedRun = RUNS["e23-synthea"]
"""The Synthea run whose settings, dataset and removal every injected run takes."""


def _experiment(
    arms: tuple[str, ...], seeds: tuple[int, ...] = (0, 1), **changes: object
) -> Experiment:
    """`BASE`'s experiment at `arms` and `seeds`, its last arm the candidate."""
    return replace(
        BASE.experiment,
        holdout_seeds=seeds,
        arms=arms,
        candidate=arms[-1],
        comparators=tuple(arm for arm in arms[:-1] if arm != "real"),
        replica_arms=(),
        criteria=(),
        **changes,
    )


def _run(experiment: Experiment) -> NamedRun:
    return replace(BASE, experiment=experiment)


def _sliced(name: str, seeds: tuple[tuple[int, ...], ...]) -> dict[str, NamedRun]:
    """A whole `name` of the seeds `seeds` joins, and one slice per entry of `seeds`."""
    whole = _experiment(
        ("none", "real", "bko-direct"), tuple(sorted({s for p in seeds for s in p}))
    )
    slices = {
        f"{name}{letter}": _run(replace(whole, holdout_seeds=part))
        for letter, part in zip("ab", seeds, strict=False)
    }
    return {name: _run(whole), **slices}


def _by_id(jobs: list[Job]) -> dict[str, Job]:
    return {job.id: job for job in jobs}


def test_a_sliced_family_plans_these_jobs(tmp_path: Path) -> None:
    runs = _sliced("e23-synthea", ((2, 3), (0, 1)))
    root, data = tmp_path / "runs", tmp_path / "data"
    r, d = str(root.absolute()), str(data.absolute())
    jobs = plan([("e23-synthea", "e23-4")], cpus=2, runs_dir=root, data_dir=data, runs=runs)
    first, second, w = "e23-syntheab", "e23-syntheaa", "e23-synthea"

    def score(run: str, folder: str) -> Job:
        return Job(
            id=f"{run}/score",
            stage="score",
            run=run,
            family=w,
            folder=folder,
            argv=(
                "score",
                run,
                "--parallel-attempts",
                "2",
                "--distance-threads",
                "2",
                "--fills",
                f"{folder}/fills.jsonl",
                "--candidates",
                f"{folder}/holdout-candidates.jsonl",
                "--data-dir",
                d,
            ),
            stdout=f"{folder}/scores.csv",
            stderr=f"{folder}/scores.log",
            outputs=(
                f"{folder}/scores.csv",
                f"{folder}/scores.log",
                f"{folder}/holdout-candidates.jsonl",
            ),
            optional=(f"{folder}/fills.jsonl",),
            commit="folder",
            needs=(),
            cpu=2,
            gpu=0,
        )

    def rows(run: str, folder: str) -> Job:
        return Job(
            id=f"{run}/rows",
            stage="rows",
            run=run,
            family=w,
            folder=f"{folder}-rows",
            argv=(
                "rows",
                run,
                "--folder",
                f"{r}/{folder}",
                "--rows",
                f"{folder}-rows/rows.jsonl",
                "--distance-threads",
                "2",
                "--data-dir",
                d,
            ),
            stdout=f"{folder}-rows/scores.csv",
            stderr=f"{folder}-rows/scores.log",
            outputs=(
                f"{folder}-rows/scores.csv",
                f"{folder}-rows/scores.log",
                f"{folder}-rows/rows.jsonl",
            ),
            optional=(),
            commit="folder",
            needs=(f"{run}/score",),
            cpu=2,
            gpu=0,
        )

    def panel(run: str, folder: str) -> Job:
        return Job(
            id=f"{run}/panel",
            stage="panel",
            run=run,
            family=w,
            folder=f"{folder}-panel",
            argv=(
                "panel",
                run,
                "--folder",
                f"{r}/{folder}",
                "--rows",
                f"{r}/{folder}-rows/rows.jsonl",
                "--forest-threads",
                "2",
                "--distance-threads",
                "2",
                "--data-dir",
                d,
            ),
            stdout=f"{folder}-panel/scores.csv",
            stderr=f"{folder}-panel/scores.log",
            outputs=(f"{folder}-panel/scores.csv", f"{folder}-panel/scores.log"),
            optional=(),
            commit="folder",
            needs=(f"{run}/rows",),
            cpu=2,
            gpu=0,
        )

    def merge(stage: Stage, folder: str, parts: tuple[str, str], needs: tuple[str, str]) -> Job:
        return Job(
            id=f"{w}/{stage}",
            stage=stage,
            run=w,
            family=w,
            folder=folder,
            argv=("merge", w, *(f"{r}/{part}/scores.csv" for part in parts)),
            stdout=f"{folder}/scores.csv",
            stderr=f"{folder}/merge.log",
            outputs=(f"{folder}/scores.csv", f"{folder}/merge.log"),
            optional=(),
            commit="folder",
            needs=needs,
            cpu=1,
            gpu=0,
        )

    def reading(stage: Stage, extra: tuple[str, ...], cpu: int) -> Job:
        return Job(
            id=f"{w}/{stage}",
            stage=stage,
            run=w,
            family=w,
            folder="e23-6",
            argv=(
                stage,
                w,
                "--runs-dir",
                r,
                "--rows",
                f"{r}/e23-4-rows/rows.jsonl",
                "--rows",
                f"{r}/e23-5-rows/rows.jsonl",
                *extra,
                "--data-dir",
                d,
            ),
            stdout=f"e23-6/{stage}.csv",
            stderr=f"e23-6/{stage}.log",
            outputs=(f"e23-6/{stage}.csv", f"e23-6/{stage}.log"),
            optional=(),
            commit="files",
            needs=(f"{first}/rows", f"{second}/rows", f"{w}/merge"),
            cpu=cpu,
            gpu=0,
        )

    expected = [
        score(first, "e23-4"),
        rows(first, "e23-4"),
        panel(first, "e23-4"),
        score(second, "e23-5"),
        rows(second, "e23-5"),
        panel(second, "e23-5"),
        merge("merge", "e23-6", ("e23-4", "e23-5"), (f"{first}/score", f"{second}/score")),
        merge(
            "panel-merge",
            "e23-6-panel",
            ("e23-4-panel", "e23-5-panel"),
            (f"{first}/panel", f"{second}/panel"),
        ),
        reading("privacy", ("--processes", "2"), 2),
        reading("truth", (), 1),
        reading("representativeness", (), 1),
        reading("contradictions", (), 1),
    ]
    assert jobs == expected


def _edges(jobs: list[Job]) -> set[tuple[str, str]]:
    return {(need, job.id) for job in jobs for need in job.needs}


def test_registered_families_e13_controls(tmp_path: Path) -> None:
    jobs = plan([("e13-controls", "e13-1")], cpus=4, runs_dir=tmp_path, data_dir=None)
    run = "e13-controls"
    assert [job.stage for job in jobs] == ["score", "rows", "panel", *READINGS]
    assert [job.folder for job in jobs] == ["e13-1", "e13-1-rows", "e13-1-panel"] + ["e13-1"] * 4
    assert _edges(jobs) == {
        (f"{run}/score", f"{run}/rows"),
        (f"{run}/rows", f"{run}/panel"),
        *((f"{run}/rows", f"{run}/{reading}") for reading in READINGS),
    }


@pytest.mark.parametrize(
    ("whole", "entry"),
    [
        ("e23-synthea", "e23"),
        ("e24-groups-thin", "e24"),
        ("e24-groups-empty", "e24"),
        ("e24-auto-thin", "e24"),
        ("e24-auto-empty", "e24"),
        ("e24-uci", "e24"),
        ("e25-groups-thin", "e25"),
        ("e25-groups-empty", "e25"),
        ("e25-thin", "e25"),
        ("e25-empty", "e25"),
        ("e25-synthea", "e25"),
        ("e25-supported-thin", "e25"),
        ("e25-supported-empty", "e25"),
    ],
)
def test_a_registered_sliced_family(tmp_path: Path, whole: str, entry: str) -> None:
    jobs = plan([(whole, f"{entry}-1")], cpus=4, runs_dir=tmp_path, data_dir=None)
    slices = [job.run for job in jobs if job.stage == "score"]
    assert slices == sorted(slices, key=lambda name: RUNS[name].experiment.holdout_seeds[0])
    assert set(slices) == {name for name in RUNS if whole in wholes_of(name, RUNS)}
    count = len(slices)
    stages = ["score", "rows", "panel"] * count + ["merge", "panel-merge", *READINGS]
    assert [job.stage for job in jobs] == stages
    assert [job.folder for job in jobs if job.stage == "score"] == [
        f"{entry}-{n}" for n in range(1, count + 1)
    ]
    home = f"{entry}-{count + 1}"
    assert [job.folder for job in jobs[3 * count :]] == [home, f"{home}-panel"] + [home] * 4
    assert _edges(jobs) == {
        *((f"{s}/score", f"{s}/rows") for s in slices),
        *((f"{s}/rows", f"{s}/panel") for s in slices),
        *((f"{s}/score", f"{whole}/merge") for s in slices),
        *((f"{s}/panel", f"{whole}/panel-merge") for s in slices),
        *((f"{s}/rows", f"{whole}/{reading}") for s in slices for reading in READINGS),
        *((f"{whole}/merge", f"{whole}/{reading}") for reading in READINGS),
    }


def test_the_e24_families_take_every_reading() -> None:
    literal = ("privacy", "truth", "representativeness", "contradictions")
    names = ("groups-thin", "groups-empty", "auto-thin", "auto-empty", "uci")
    assert {readings(f"e24-{name}", RUNS) for name in names} == {literal}


def test_the_e24_queue_puts_each_merged_folder_after_its_ten_slices(tmp_path: Path) -> None:
    """The three requests `mac-e24` starts with, whose merged scores land in their homes."""
    requests = [("e24-groups-thin", "e24-1"), ("e24-groups-empty", "e24-12"), ("e24-uci", "e24-23")]
    jobs = plan(requests, cpus=16, runs_dir=tmp_path, data_dir=None)
    merged = {job.run: job.folder for job in jobs if job.stage == "merge"}
    homes = {"e24-groups-thin": "e24-11", "e24-groups-empty": "e24-22", "e24-uci": "e24-33"}
    assert merged == homes
    for name, _ in requests:
        assert sum(job.family == name for job in jobs) == 36


def test_the_e25_queue_puts_each_merged_folder_after_its_ten_slices(tmp_path: Path) -> None:
    """The seven requests `mac-e25` starts with: 36 jobs each, and every reading."""
    requests = [
        ("e25-groups-thin", "e25-1"),
        ("e25-groups-empty", "e25-12"),
        ("e25-thin", "e25-23"),
        ("e25-empty", "e25-34"),
        ("e25-synthea", "e25-45"),
        ("e25-supported-thin", "e25-56"),
        ("e25-supported-empty", "e25-67"),
    ]
    jobs = plan(requests, cpus=16, runs_dir=tmp_path, data_dir=None)
    assert {job.run: job.folder for job in jobs if job.stage == "merge"} == {
        "e25-groups-thin": "e25-11",
        "e25-groups-empty": "e25-22",
        "e25-thin": "e25-33",
        "e25-empty": "e25-44",
        "e25-synthea": "e25-55",
        "e25-supported-thin": "e25-66",
        "e25-supported-empty": "e25-77",
    }
    literal = ("privacy", "truth", "representativeness", "contradictions")
    for name, _ in requests:
        assert sum(job.family == name for job in jobs) == 36
        assert readings(name, RUNS) == literal


def test_a_paid_run_is_refused(tmp_path: Path) -> None:
    with pytest.raises(EvaluationError, match="bko-direct-perturbed"):
        plan([("e10-pilot-thin", "e10-1")], cpus=4, runs_dir=tmp_path, data_dir=None)


def test_an_unknown_run_is_refused(tmp_path: Path) -> None:
    with pytest.raises(EvaluationError, match="no-such-run"):
        plan([("no-such-run", "e1-1")], cpus=4, runs_dir=tmp_path, data_dir=None)


def test_a_slice_named_as_a_request_is_refused(tmp_path: Path) -> None:
    with pytest.raises(EvaluationError, match="slice of 'e23-synthea'"):
        plan([("e23-syntheaa", "e23-1")], cpus=4, runs_dir=tmp_path, data_dir=None)


@pytest.mark.parametrize("folder", ["e13-1", "e23-1-rows", "e23"])
def test_an_id_of_another_entry_or_shape_is_refused(tmp_path: Path, folder: str) -> None:
    with pytest.raises(EvaluationError, match=f"'{folder}' is not"):
        plan([("e23-synthea", folder)], cpus=4, runs_dir=tmp_path, data_dir=None)


def test_an_existing_folder_is_refused(tmp_path: Path) -> None:
    (tmp_path / "e13-3-rows").mkdir()
    with pytest.raises(EvaluationError, match="e13-3-rows"):
        plan([("e13-controls", "e13-3")], cpus=4, runs_dir=tmp_path, data_dir=None)
    kept = plan(
        [("e13-controls", "e13-3")],
        cpus=4,
        runs_dir=tmp_path,
        data_dir=None,
        complete={"e13-3-rows"},
    )
    assert [job.folder for job in kept][:3] == ["e13-3", "e13-3-rows", "e13-3-panel"]


def test_two_requests_that_share_a_folder_are_refused(tmp_path: Path) -> None:
    with pytest.raises(EvaluationError, match="e23-5"):
        plan(
            [("e23-synthea", "e23-1"), ("e23-thin", "e23-5")],
            cpus=4,
            runs_dir=tmp_path,
            data_dir=None,
        )


@pytest.mark.parametrize(
    "seeds", [((0, 1), (1, 2)), ((0, 1), (2, 3))], ids=["overlapping", "short"]
)
def test_slices_that_do_not_partition_the_whole_are_refused(
    tmp_path: Path, seeds: tuple[tuple[int, ...], ...]
) -> None:
    runs = _sliced("e23-synthea", seeds)
    runs["e23-synthea"] = _run(_experiment(("none", "real", "bko-direct"), (0, 1, 2, 3, 4, 5)))
    with pytest.raises(EvaluationError, match="do not partition"):
        plan([("e23-synthea", "e23-1")], cpus=4, runs_dir=tmp_path, data_dir=None, runs=runs)


@pytest.mark.parametrize(
    ("name", "experiment", "expected"),
    [
        (
            "x1-free",
            _experiment(("none", "real", "bko-direct")),
            ("truth", "representativeness", "contradictions"),
        ),
        (
            "e23-synthea",
            _experiment(
                ("none", "bko-direct"),
                removal=None,
                flagged_cell=(">=65", "female", 1),
                quota_rule=QuotaRule.FILL_TO,
            ),
            ("privacy", "contradictions"),
        ),
        (
            "e23-synthea",
            _experiment(("none", "bko-direct")),
            ("privacy", "truth", "contradictions"),
        ),
    ],
    ids=["no reference arm", "no removal", "no real"],
)
def test_readings_follow_the_run(
    name: str, experiment: Experiment, expected: tuple[str, ...]
) -> None:
    assert readings(name, {name: _run(experiment)}) == expected


def test_a_run_privacy_applies_to_whose_family_is_misregistered_is_refused() -> None:
    runs = {"e23-synthea": _run(_experiment(("none", "real")))}
    with pytest.raises(EvaluationError, match="lacks its reference arm 'bko-direct'"):
        readings("e23-synthea", runs)


WHOLES = sorted(
    name
    for name, run in RUNS.items()
    if not wholes_of(name, RUNS) and not any(arm in PAID_ARMS for arm in run.experiment.arms)
)
"""Every registered run the queue takes as a request: free, and not a slice."""


@pytest.mark.parametrize("name", WHOLES)
def test_every_planned_argv_of_a_registered_run_parses(tmp_path: Path, name: str) -> None:
    jobs = plan(
        [(name, f"{name.partition('-')[0]}-1")],
        cpus=4,
        runs_dir=tmp_path,
        data_dir=tmp_path / "data",
    )
    assert jobs
    commands = parser(None)
    for job in jobs:
        with contextlib.redirect_stderr(io.StringIO()) as err:
            try:
                parsed = commands.parse_args(list(job.argv))
            except SystemExit:
                pytest.fail(f"{job.id}'s argv {job.argv} does not parse: {err.getvalue()}")
        assert parsed.command == ("merge" if job.stage == "panel-merge" else job.stage)


def test_a_free_run_has_no_log_flag_and_fills_is_optional(tmp_path: Path) -> None:
    runs = {"x1-free": _run(_experiment(("none", "real", "ctgan")))}
    jobs = plan([("x1-free", "x1-1")], cpus=4, runs_dir=tmp_path, data_dir=None, runs=runs)
    score = _by_id(jobs)["x1-free/score"]
    assert score.argv == (
        "score",
        "x1-free",
        "--parallel-attempts",
        "4",
        "--distance-threads",
        "4",
        "--fills",
        "x1-1/fills.jsonl",
    )
    assert score.outputs == ("x1-1/scores.csv", "x1-1/scores.log")
    assert score.optional == ("x1-1/fills.jsonl",)
    direct = _by_id(plan([("e13-controls", "e13-1")], cpus=4, runs_dir=tmp_path, data_dir=None))
    assert "--log" not in direct["e13-controls/score"].argv
    assert "--candidates" in direct["e13-controls/score"].argv


def test_merge_takes_only_run_and_scores(tmp_path: Path) -> None:
    runs = _sliced("e23-synthea", ((0, 1), (2, 3)))
    data = tmp_path / "data"
    jobs = _by_id(
        plan([("e23-synthea", "e23-7")], cpus=8, runs_dir=tmp_path, data_dir=data, runs=runs)
    )
    root = str(tmp_path.absolute())
    assert jobs["e23-synthea/merge"].argv == (
        "merge",
        "e23-synthea",
        f"{root}/e23-7/scores.csv",
        f"{root}/e23-8/scores.csv",
    )
    assert jobs["e23-synthea/panel-merge"].argv == (
        "merge",
        "e23-synthea",
        f"{root}/e23-7-panel/scores.csv",
        f"{root}/e23-8-panel/scores.csv",
    )
    others = [job for job in jobs.values() if job.stage not in {"merge", "panel-merge"}]
    assert all(job.argv[-2:] == ("--data-dir", str(data.absolute())) for job in others)


def test_readings_take_every_slice_store_and_the_runs_dir(tmp_path: Path) -> None:
    jobs = plan([("e23-synthea", "e23-1")], cpus=4, runs_dir=tmp_path, data_dir=None)
    root = str(tmp_path.absolute())
    folders = [job.folder for job in jobs if job.stage == "score"]
    stores = [f"{root}/{folder}-rows/rows.jsonl" for folder in folders]
    [home] = {job.folder for job in jobs if job.stage == "merge"}
    taken = [job for job in jobs if job.stage in READINGS]
    assert [job.stage for job in taken] == list(READINGS)
    for job in taken:
        argv = list(job.argv)
        assert argv[:4] == [job.stage, "e23-synthea", "--runs-dir", root]
        assert [argv[i + 1] for i, flag in enumerate(argv) if flag == "--rows"] == stores
        assert (job.stdout, job.stderr) == (f"{home}/{job.stage}.csv", f"{home}/{job.stage}.log")
        assert job.commit == "files"


@pytest.mark.parametrize(("cpus", "width"), [(1, 1), (2, 2), (18, WIDTH)])
def test_each_job_carries_its_share_as_flags_and_weight(
    tmp_path: Path, cpus: int, width: int
) -> None:
    jobs = _by_id(plan([("e13-controls", "e13-1")], cpus=cpus, runs_dir=tmp_path, data_dir=None))
    share = str(width)

    def flag(job: str, name: str) -> str:
        argv = jobs[job].argv
        return argv[argv.index(name) + 1]

    run = "e13-controls"
    assert flag(f"{run}/score", "--parallel-attempts") == share
    assert flag(f"{run}/score", "--distance-threads") == share
    assert flag(f"{run}/rows", "--distance-threads") == share
    assert flag(f"{run}/panel", "--forest-threads") == share
    assert flag(f"{run}/panel", "--distance-threads") == share
    assert flag(f"{run}/privacy", "--processes") == str(cpus)
    assert {
        stage: jobs[f"{run}/{stage}"].cpu for stage in ("score", "rows", "panel")
    } == dict.fromkeys(("score", "rows", "panel"), width)
    assert jobs[f"{run}/privacy"].cpu == cpus
    assert [jobs[f"{run}/{r}"].cpu for r in READINGS[1:]] == [1, 1, 1]


@pytest.mark.parametrize(
    ("name", "arm", "weights"),
    [
        ("x1-free", "tabsyn", {"score": (2, 1), "rows": (2, 1), "panel": (2, 0)}),
        ("x1-free", "forest-diffusion", {"score": (8, 0), "rows": (8, 0), "panel": (2, 0)}),
        ("x1-free", "ctgan", {"score": (2, 0), "rows": (2, 0), "panel": (2, 0)}),
        ("b4-tabpfn-thin", "bko-direct", {"score": (2, 0), "rows": (2, 0), "panel": (2, 1)}),
    ],
    ids=["cuda arm", "forest-diffusion", "in-lock", "panel.EXTRA family"],
)
def test_gpu_and_cpu_weights(
    tmp_path: Path, name: str, arm: str, weights: dict[str, tuple[int, int]]
) -> None:
    runs = {name: _run(_experiment(("none", "real", arm)))}
    jobs = _by_id(
        plan(
            [(name, "x1-1" if name == "x1-free" else "b4-1")],
            cpus=2,
            runs_dir=tmp_path,
            data_dir=None,
            runs=runs,
        )
    )
    assert {
        stage: (jobs[f"{name}/{stage}"].cpu, jobs[f"{name}/{stage}"].gpu) for stage in weights
    } == weights
    assert all(job.gpu == 0 for job in jobs.values() if job.stage not in weights)
    bench = arm in {"tabsyn", "forest-diffusion"}
    score, panel = jobs[f"{name}/score"], jobs[f"{name}/panel"]
    assert ("--fits" in score.argv, f"{score.folder}/fits.jsonl" in score.outputs) == (bench, bench)
    extra = name == "b4-tabpfn-thin"
    assert ("--fits" in panel.argv, f"{panel.folder}/fits.jsonl" in panel.outputs) == (extra, extra)


def test_each_slice_of_a_family_that_scores_a_classifier_outside_the_lock_takes_fits(
    tmp_path: Path,
) -> None:
    jobs = plan([("b4-tabpfn-thin", "b4-1")], cpus=2, runs_dir=tmp_path, data_dir=None)
    panels = [job for job in jobs if job.stage == "panel"]
    assert len(panels) > 1
    assert all(job.run != job.family for job in panels)
    for job in panels:
        assert (job.gpu, f"{job.folder}/fits.jsonl" in job.outputs) == (1, True)
        assert job.argv[job.argv.index("--fits") + 1] == f"{job.folder}/fits.jsonl"


@pytest.mark.parametrize(
    ("name", "folder"),
    [
        ("e26-support-empty", "e26-1"),
        ("e26-support-arf", "e26-1"),
        ("e27-acs-tabpfn", "e27-1"),
        ("e13-controls", "e13-1"),
    ],
)
def test_every_job_follows_each_job_whose_folder_it_reads_or_joins(
    tmp_path: Path, name: str, folder: str
) -> None:
    """Through `needs`, so a resume that runs a damaged job again runs each of its readers again.

    A job reads the folders its arguments name under the runs root, and, through a store
    `<folder>-rows`, the folder the store's header is bound to.
    """
    jobs = plan([(name, folder)], cpus=4, runs_dir=tmp_path, data_dir=None)
    writers = {job.folder: job.id for job in jobs if job.commit == "folder"}
    closure: dict[str, set[str]] = {}
    for job in jobs:
        assert set(job.needs) <= set(closure), "the plan puts a job after the jobs it needs"
        closure[job.id] = set(job.needs).union(*(closure[need] for need in job.needs))
        root = f"{tmp_path.absolute()}/"
        read = {part.removeprefix(root).split("/")[0] for part in job.argv if part.startswith(root)}
        assert bool(read) == (job.stage != "score")
        assert read <= set(writers)
        read |= {part.removesuffix("-rows") for part in read if part.endswith("-rows")}
        if job.commit == "files":
            read.add(job.folder)
        assert {writers[part] for part in read} <= closure[job.id], job.id
