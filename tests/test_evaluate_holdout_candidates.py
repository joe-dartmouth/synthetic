"""The per-holdout candidates file: every candidate a BKO arm generates, with its outcome.

Every call goes to a `ScriptedSend`; no test reaches the API.
"""

from __future__ import annotations

import dataclasses
import io
import json
import logging
import math
from collections import Counter
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from bko.datasets.sources import UCI_HEART_DISEASE
from bko.datasets.uci import load_uci
from bko.evaluate import holdout_candidates
from bko.evaluate.__main__ import Context, main
from bko.evaluate.data import digest
from bko.evaluate.direct_arms import (
    DRAW_ARM,
    DRAW_LOGIC_ARM,
    DRAW_NOEXCLUSIVE_ARM,
    DRAW_NOFLOOR_ARM,
    DRAW_NOHIER_ARM,
    DRAW_NOMAP_ARM,
)
from bko.evaluate.errors import CandidatesFormatError
from bko.evaluate.experiment import COHERENT_ARM, DIRECT_2_ARM, DIRECT_ARM, PERTURBED_ARM, PRAM_ARM
from bko.evaluate.guided import SEQUENTIAL, Knowledge
from bko.evaluate.guided_run import guided_arms
from bko.evaluate.holdout_candidates import (
    PERTURBS,
    SCHEMA,
    SCORED,
    Candidate,
    CandidateFile,
    Origin,
    Seen,
    read,
)
from bko.evaluate.perturbed import OUTCOMES as OUTCOMES_MERGED
from bko.evaluate.perturbed import named
from bko.generate.messages import SETTINGS, Reply
from tests._evaluate_bko_fixtures import (
    BAD,
    NARROW,
    PIN,
    REPLICAS,
    candidates_for,
    context,
    replica_script,
    score_argv,
    scripted,
)
from tests._evaluate_fixtures import FAST_ARMS, GRADED_DATA
from tests._fusion_fixtures import young
from tests._generate_fixtures import ScriptedSend, reply
from tests._validate_fixtures import PLANTED, planted


OLD: Final = planted(age=63, sex=0, target=1)
"""A valid candidate of `(">=55", "female", 1)`, a cell E1's gap request here does not ask for."""

KEYS: Final = {
    "kind",
    "holdout",
    "arm",
    "fill",
    "attempt",
    "returned",
    "call",
    "cell",
    "position",
    "outcome",
    "failed",
}
"""The keys every candidate line holds, beside exactly one of `candidate` and `undecoded`."""

HEADER: Final = (
    b'{"kind": "header", "schema": 2, "run": "e1", "frame": "uci", "data": "", "releases": {}, '
    b'"settings": {}}\n'
)
"""A header line with no candidate after it."""

LINE: Final = {
    "kind": "candidate",
    "holdout": 0,
    "arm": "bko",
    "fill": "gap",
    "attempt": 1,
    "returned": True,
    "call": 1,
    "cell": "<55/female/1",
    "position": 0,
    "undecoded": "short",
    "outcome": "rejected",
    "failed": ["fields"],
}
"""A well-formed candidate line: an undecoded record."""

SOURCES: Final = {"candidates": "gap", "replica-candidates": "replica"}
"""Each candidate-count source of the scores, by the fill it counts."""


def _run(ctx: Context, log: Path, tmp_path: Path, *flag: str) -> str:
    out = io.StringIO()
    assert main(score_argv(log, tmp_path, *flag), context=ctx, out=out) == 0
    return out.getvalue()


def _counts(lines: tuple[Candidate, ...]) -> dict[tuple[str, int, str, str], float]:
    """Each (arm, holdout, fill, measure) as the scores count it, read from the lines."""
    found: Counter[tuple[str, int, str, str]] = Counter()
    for line in lines:
        key = (line.arm, line.holdout, line.fill)
        found[*key, "generated"] += 1
        found[*key, "passed"] += line.outcome != "rejected"
        if line.outcome.startswith("dropped-"):
            found[*key, line.outcome] += 1
    return {key: float(count) for key, count in found.items() if count}


def _scored(text: str) -> dict[tuple[str, int, str, str], float]:
    frame = pd.read_csv(io.StringIO(text))
    counted = frame[frame["source"].isin(SOURCES)]
    columns = ("arm", "holdout", "source", "measure", "value")
    return {
        (str(arm), int(holdout), SOURCES[str(source)], str(measure)): float(value)
        for arm, holdout, source, measure, value in counted[list(columns)].to_numpy().tolist()
        if value
    }


def test_a_paid_run_keeps_every_candidate_and_a_replay_rewrites_it(tmp_path, caplog):
    send = replica_script()
    ctx, _ = context(send)
    ctx = dataclasses.replace(ctx, experiment=REPLICAS)
    log = tmp_path / "calls.jsonl"
    caplog.set_level(logging.INFO)
    text = _run(ctx, log, tmp_path)
    send.assert_consumed()
    data = candidates_for(log).read_bytes()
    kept = read(data)
    assert kept.header == {
        "kind": "header",
        "schema": SCHEMA,
        "run": "e1",
        "frame": "uci",
        "data": digest(load_uci(tmp_path / "data", source=PIN)),
        "releases": {prefix: source.sha256 for prefix, source in ctx.releases.items()},
        "settings": json.loads(json.dumps(dataclasses.asdict(SETTINGS))),
    }
    assert _counts(kept.candidates) == _scored(text)
    assert {line.fill for line in kept.candidates} == {"gap", "replica"}
    assert {line.arm for line in kept.candidates} == set(REPLICAS.arms[1:])
    rejected = [line for line in kept.candidates if line.outcome == "rejected"]
    assert [(line.arm, line.fill, line.failed) for line in rejected] == [
        ("bko", "replica", ("code:cp",)),
        ("bko", "replica", ("code:cp",)),
    ]
    assert rejected[0].candidate == PLANTED["code:cp"]
    replayed = tmp_path / "replay.jsonl"
    again = _run(
        dataclasses.replace(ctx, send=ScriptedSend), replayed, tmp_path, "--replay", str(log)
    )
    assert again == text
    assert candidates_for(replayed).read_bytes() == data


def _outcome_replies() -> tuple[Reply, ...]:
    """Holdout 0 keeps, drops for cell and quota and rejects; holdout 1 refuses, then returns.

    Holdout 0's well call holds one record of a cell not asked, its sick call one record past the
    quota and one that fails `code:cp`. Holdout 1's first attempt drops every record for range
    over three rounds and is refused; its second leaves one sick record undecoded, then asks it
    again.
    """
    first = (
        reply([*[young(0)] * 12, OLD]),
        reply([*[young(1)] * 16, young(1), PLANTED["code:cp"]]),
    )
    refused = (reply([BAD] * 12), reply([BAD] * 16)) * 3
    second = (reply([young(0)] * 12), reply([young(1)] * 15), reply([young(1)]))
    return (*first, *refused, *second)


def test_each_line_holds_its_keys_sorted_and_one_candidate_or_reason(tmp_path):
    ctx, _ = context(ScriptedSend(*_outcome_replies()))
    log = tmp_path / "calls.jsonl"
    _run(ctx, log, tmp_path)
    header, *lines = candidates_for(log).read_text(encoding="utf-8").splitlines()
    for raw in (header, *lines):
        assert raw == json.dumps(json.loads(raw), sort_keys=True)
    for raw in lines:
        line = json.loads(raw)
        assert line["kind"] == "candidate"
        extra = set(line) - KEYS
        assert extra in ({"candidate"}, {"undecoded"}), line
    assert candidates_for(log).stat().st_mode & 0o777 == 0o600


def test_every_outcome_is_kept_with_its_attempt_and_call(tmp_path):
    ctx, _ = context(ScriptedSend(*_outcome_replies()))
    log = tmp_path / "calls.jsonl"
    text = _run(ctx, log, tmp_path)
    lines = read(candidates_for(log).read_bytes()).candidates
    assert _counts(lines) == _scored(text)
    first, second = NARROW.holdout_seeds
    early = [line for line in lines if line.holdout == first]
    assert Counter(line.outcome for line in early) == {
        "kept": 28,
        "dropped-cell": 1,
        "dropped-quota": 1,
        "rejected": 1,
    }
    assert {(line.attempt, line.returned) for line in early} == {(1, True)}
    assert [(line.call, line.cell, line.position) for line in early[:2]] == [
        (1, "<55/female/0", 0),
        (1, "<55/female/0", 1),
    ]
    assert early[12].outcome == "dropped-cell"
    assert early[12].candidate == OLD
    (rejected,) = [line for line in early if line.outcome == "rejected"]
    assert rejected.failed == ("code:cp",)
    assert (rejected.call, rejected.position) == (2, 17)
    late = [line for line in lines if line.holdout == second]
    refused = [line for line in late if line.attempt == 1]
    assert len(refused) == 84
    assert {(line.returned, line.outcome) for line in refused} == {(False, "dropped-range")}
    returned = [line for line in late if line.attempt == 2]
    assert {line.returned for line in returned} == {True}
    (undecoded,) = [line for line in returned if line.undecoded is not None]
    assert undecoded.undecoded == "short"
    assert undecoded.candidate is None
    assert (undecoded.outcome, undecoded.failed) == ("rejected", ("fields",))
    assert [line.call for line in returned][-1] == 11
    assert {line.fill for line in lines} == {"gap"}
    assert {line.failed for line in lines if line.outcome != "rejected"} == {()}


def test_a_bko_run_without_candidates_exits_two_before_any_download_or_log(tmp_path, caplog):
    send = scripted()
    ctx, opener = context(send)
    log = tmp_path / "calls.jsonl"
    argv = ["score", "--log", str(log), "--data-dir", str(tmp_path / "data")]
    assert main(argv, context=ctx, out=io.StringIO()) == 2
    assert "--candidates is required" in caplog.text
    assert not log.exists()
    assert opener.calls == []
    assert send.calls == []


def test_an_existing_candidates_file_exits_two_before_the_call_log(tmp_path):
    send = scripted()
    ctx, opener = context(send)
    log = tmp_path / "calls.jsonl"
    candidates_for(log).write_text("", encoding="utf-8")
    assert main(score_argv(log, tmp_path), context=ctx, out=io.StringIO()) == 2
    assert candidates_for(log).read_text(encoding="utf-8") == ""
    assert not log.exists()
    assert opener.calls == []
    assert send.calls == []


def test_candidates_need_a_bko_arm(tmp_path, caplog):
    ctx, _ = context(scripted(), arms={"none": FAST_ARMS["none"], "bko": FAST_ARMS["bko"]})
    path = tmp_path / "candidates.jsonl"
    argv = ["score", "--candidates", str(path), "--data-dir", str(tmp_path / "data")]
    assert main(argv, context=ctx, out=io.StringIO()) == 2
    assert "--candidates needs a BKO arm" in caplog.text
    assert not path.exists()


@pytest.mark.parametrize("spelling", ["calls.jsonl", "sub/../calls.jsonl"])
def test_candidates_and_the_call_log_must_be_two_files(tmp_path, caplog, spelling):
    ctx, opener = context(scripted())
    (tmp_path / "sub").mkdir()
    log = tmp_path / "calls.jsonl"
    argv = ["score", "--log", str(log), "--candidates", str(tmp_path / spelling)]
    assert main([*argv, "--data-dir", str(tmp_path / "data")], context=ctx, out=io.StringIO()) == 2
    assert "name one file" in caplog.text
    assert not log.exists()
    assert opener.calls == []


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b'{"kind": "candidate"}\n',
        b'{"kind": "header", "schema": 0}\n',
        HEADER + b'{"kind": "candidate", "holdout": 0}\n',
        HEADER.replace(b'"schema": 2', b'"schema": 0'),
        HEADER + HEADER,
        HEADER + json.dumps({**LINE, "holdout": "0"}).encode() + b"\n",
        HEADER + json.dumps({**LINE, "failed": []}).encode() + b"\n",
        HEADER + json.dumps({**LINE, "outcome": "kept"}).encode() + b"\n",
        HEADER.replace(b'"schema": 2', b'"schema": true'),
        HEADER + json.dumps({**LINE, "undecoded": None}).encode() + b"\n",
        HEADER + json.dumps({**LINE, "outcome": "dropped-range", "failed": []}).encode() + b"\n",
        b"not json\n",
    ],
)
def test_read_refuses_a_file_that_is_not_a_candidates_file(data):
    with pytest.raises(CandidatesFormatError):
        read(data)


def test_schema_2_reads_a_prescribing_arms_concept_drop():
    dropped = {
        **{key: value for key, value in LINE.items() if key != "undecoded"},
        "arm": "bko-skeleton",
        "candidate": {"age": 40},
        "outcome": "dropped-concepts",
        "failed": [],
    }
    (line,) = read(HEADER + json.dumps(dropped).encode() + b"\n").candidates
    assert (line.arm, line.outcome) == ("bko-skeleton", "dropped-concepts")


RANKED: Final = {
    **{key: value for key, value in LINE.items() if key != "undecoded"},
    "arm": "bko-curated",
    "candidate": {"age": 40},
    "outcome": "dropped-likelihood",
    "failed": [],
    "score": {"likelihood": -4.25},
}
"""A schema-3 line of the ranking arm, with its score."""


SCHEMA_3: Final = HEADER.replace(b'"schema": 2', b'"schema": 3')
"""A schema-3 header line: lines may hold a `score`, and none a `perturb`."""

SCHEMA_4: Final = HEADER.replace(b'"schema": 2', b'"schema": 4')
"""A schema-4 header line: lines may hold a `score` and a `perturb`."""

PERTURBED: Final = {
    **{key: value for key, value in LINE.items() if key != "undecoded"},
    "arm": "bko-direct-perturbed",
    "candidate": {"age": 40},
    "outcome": "kept",
    "failed": [],
    "perturb": "refused_keys",
}
"""A schema-4 line of a perturbation arm, with its result."""


def test_read_accepts_schemas_1_to_4():
    assert SCHEMA == 4
    heads = (json.dumps(SCHEMA_1_HEADER).encode() + b"\n", HEADER, SCHEMA_3, SCHEMA_4)
    for head in heads:
        (line,) = read(head + json.dumps(LINE).encode() + b"\n").candidates
        assert line.line() == LINE
    undrawable = {**RANKED, "score": {"likelihood": None}}
    curated = {
        **RANKED,
        "arm": "cllm",
        "outcome": "kept",
        "score": {"aleatoric": 0.1, "confidence": 0.9},
    }
    for head in (SCHEMA_3, SCHEMA_4):
        for scored in (RANKED, undrawable, curated):
            (line,) = read(head + json.dumps(scored).encode() + b"\n").candidates
            assert line.score == scored["score"]
            assert line.line() == scored
    for head in heads[:2]:
        with pytest.raises(CandidatesFormatError, match="keys"):
            read(head + json.dumps(RANKED).encode() + b"\n")
    for score in (
        "high",
        [],
        {"likelihood": "high"},
        {"likelihood": True},
        {"likelihood": 1e999},
        {"likelihood": 10**400},
    ):
        with pytest.raises(CandidatesFormatError, match="wrong type"):
            read(SCHEMA_3 + json.dumps({**RANKED, "score": score}).encode() + b"\n")


def test_a_schema_3_file_with_scores_still_reads():
    (line,) = read(SCHEMA_3 + json.dumps(RANKED).encode() + b"\n").candidates
    assert (line.arm, line.score, line.perturb) == ("bko-curated", {"likelihood": -4.25}, None)
    assert line.line() == RANKED


def test_a_perturb_key_on_a_schema_3_line_is_refused():
    with pytest.raises(CandidatesFormatError, match="keys"):
        read(SCHEMA_3 + json.dumps(PERTURBED).encode() + b"\n")
    (line,) = read(SCHEMA_4 + json.dumps(PERTURBED).encode() + b"\n").candidates
    assert line.perturb == "refused_keys"
    assert line.line() == PERTURBED


@pytest.mark.parametrize("result", [1, None, ["perturbed"]])
def test_a_perturb_value_that_is_not_a_string_is_refused(result):
    with pytest.raises(CandidatesFormatError, match="wrong type"):
        read(SCHEMA_4 + json.dumps({**PERTURBED, "perturb": result}).encode() + b"\n")


@pytest.mark.parametrize(
    "result", ["rewritten", "refused_", "refused_other", "Perturbed", "changed", "refused_ keys"]
)
def test_a_perturb_value_outside_its_arms_set_is_refused(result):
    with pytest.raises(CandidatesFormatError, match="not one of bko-direct-perturbed's"):
        read(SCHEMA_4 + json.dumps({**PERTURBED, "perturb": result}).encode() + b"\n")


@pytest.mark.parametrize("result", ["perturbed", "refused_keys", "refused_empty"])
def test_a_rewrite_result_on_the_pram_arm_is_refused(result):
    line = {**PERTURBED, "arm": PRAM_ARM, "perturb": result}
    with pytest.raises(CandidatesFormatError, match="not one of bko-direct-pram's"):
        read(SCHEMA_4 + json.dumps(line).encode() + b"\n")


@pytest.mark.parametrize("arm", [DIRECT_ARM, "bko", "cllm"])
def test_a_perturb_on_an_arm_that_perturbs_nothing_is_refused(arm):
    line = {**PERTURBED, "arm": arm, "perturb": "unchanged"}
    with pytest.raises(CandidatesFormatError, match=f"its arm {arm!r} perturbs nothing"):
        read(SCHEMA_4 + json.dumps(line).encode() + b"\n")


def test_the_perturbation_arms_are_the_experiments():
    coherent = {
        *(COHERENT_ARM, DIRECT_2_ARM, DRAW_ARM),
        *(DRAW_NOHIER_ARM, DRAW_NOMAP_ARM, DRAW_LOGIC_ARM, DRAW_NOFLOOR_ARM),
        DRAW_NOEXCLUSIVE_ARM,
    }
    assert set(PERTURBS) == {PERTURBED_ARM, PRAM_ARM, *coherent}
    assert PERTURBS[PRAM_ARM] == {"changed", "unchanged"}
    assert all(PERTURBS[arm] == {"changed", "unchanged"} for arm in coherent)


@pytest.mark.parametrize("outcome", OUTCOMES_MERGED)
def test_every_merge_outcome_reads_on_the_rewrite_arm(outcome):
    (line,) = read(
        SCHEMA_4 + json.dumps({**PERTURBED, "perturb": named(outcome)}).encode() + b"\n"
    ).candidates
    assert line.perturb == named(outcome)


def test_the_rewrite_arms_results_are_its_merge_outcomes_named():
    assert PERTURBS[PERTURBED_ARM] == {named(outcome) for outcome in OUTCOMES_MERGED}


def test_a_line_nested_past_the_recursion_limit_is_refused():
    nested = b"[" * 1_000_000 + b"]" * 1_000_000
    with pytest.raises(CandidatesFormatError, match="UTF-8 JSON lines"):
        read(SCHEMA_4 + nested + b"\n")


def test_a_line_without_perturb_writes_no_perturb_key():
    seen = Seen(None, "<55/female/1", 0, {"age": 40}, None, "kept", ())
    assert "perturb" not in Candidate(0, "bko-direct", "gap", 1, True, seen).line()
    changed = dataclasses.replace(seen, perturb="unchanged")
    line = Candidate(0, "bko-direct-pram", "gap", 1, True, changed).line()
    assert line["perturb"] == "unchanged"


@pytest.mark.parametrize(
    "line",
    [
        {**RANKED, "score": {"likelihood": -1.0, "confidence": 0.9}},
        {**RANKED, "arm": "cllm", "outcome": "kept", "score": {"aleatoric": 0.1}},
        {**RANKED, "arm": "bko-direct-pram", "score": {}},
    ],
    ids=["extra", "short", "empty"],
)
def test_a_score_whose_names_are_not_its_arms_is_refused(line):
    with pytest.raises(CandidatesFormatError, match="score"):
        read(SCHEMA_4 + json.dumps(line).encode() + b"\n")


def test_a_misspelled_score_name_is_refused():
    with pytest.raises(CandidatesFormatError, match="likelihood"):
        read(SCHEMA_4 + json.dumps({**RANKED, "score": {"likelihod": -1.0}}).encode() + b"\n")


def test_a_cllm_line_scored_by_likelihood_is_refused():
    line = {**RANKED, "arm": "cllm", "score": {"likelihood": -1.0}}
    with pytest.raises(CandidatesFormatError, match="aleatoric"):
        read(SCHEMA_3 + json.dumps(line).encode() + b"\n")


def test_a_curated_line_scored_by_confidence_is_refused():
    line = {**RANKED, "score": {"confidence": 0.9}}
    with pytest.raises(CandidatesFormatError, match="score"):
        read(SCHEMA_4 + json.dumps(line).encode() + b"\n")


def test_a_score_on_an_arm_that_scores_nothing_is_refused():
    line = {**RANKED, "arm": "bko"}
    with pytest.raises(CandidatesFormatError, match="scores nothing"):
        read(SCHEMA_4 + json.dumps(line).encode() + b"\n")


def test_each_arms_scores_read():
    for arm, names in SCORED.items():
        score = dict.fromkeys(sorted(names), -0.5)
        (line,) = read(
            SCHEMA_4 + json.dumps({**RANKED, "arm": arm, "score": score}).encode() + b"\n"
        ).candidates
        assert (line.arm, line.score) == (arm, score)
    assert set(SCORED) == {"bko-curated", "cllm"}


def test_a_score_of_nan_is_refused_at_write_time(tmp_path):
    seen = Seen(1, "<55/female/1", 0, {"age": 40}, None, "kept", (), {"confidence": math.nan})
    path = tmp_path / "candidates.jsonl"
    with CandidateFile(path, Origin("e1", GRADED_DATA, {}), SETTINGS) as kept:
        before = path.read_bytes()
        with pytest.raises(ValueError, match="JSON compliant"):
            kept.write([Candidate(0, "cllm", "replica", 1, True, seen)])
    assert path.read_bytes() == before


def test_read_takes_a_header_and_a_well_formed_line():
    kept = read(HEADER + json.dumps(LINE).encode() + b"\n")
    assert kept.header["run"] == "e1"
    (line,) = kept.candidates
    assert (line.undecoded, line.candidate, line.failed) == ("short", None, ("fields",))
    assert line.line() == LINE
    assert read(HEADER).candidates == ()


def test_a_call_log_that_cannot_be_made_leaves_no_candidates_file(tmp_path):
    log = tmp_path / "calls.jsonl"
    log.write_text("", encoding="utf-8")
    candidates = tmp_path / "candidates.jsonl"
    knowledge = Knowledge("x", {}, (), ())
    origin = Origin("e1", GRADED_DATA, {})
    with (
        pytest.raises(FileExistsError),
        guided_arms(
            ("bko",),
            knowledge,
            NARROW,
            log=log,
            candidates=candidates,
            origin=origin,
            send=ScriptedSend,
            run="e1",
            limits=SEQUENTIAL,
        ),
    ):
        pass
    assert not candidates.exists()


def _arms(tmp_path: Path, send) -> tuple[Path, Path]:
    """Enter `guided_arms` over files in `tmp_path` with `send`; return the two paths."""
    log, candidates = tmp_path / "calls.jsonl", tmp_path / "candidates.jsonl"
    with guided_arms(
        ("bko",),
        Knowledge("x", {}, (), ()),
        NARROW,
        log=log,
        candidates=candidates,
        origin=Origin("e1", GRADED_DATA, {}),
        send=send,
        run="e1",
        limits=SEQUENTIAL,
    ):
        pass
    return log, candidates


def test_a_send_that_cannot_be_built_leaves_neither_file(tmp_path):
    def unbuildable():
        raise RuntimeError("no credential")

    with pytest.raises(RuntimeError, match="no credential"):
        _arms(tmp_path, unbuildable)
    assert list(tmp_path.iterdir()) == []


def test_an_existing_candidates_file_is_refused_and_left_untouched(tmp_path):
    candidates = tmp_path / "candidates.jsonl"
    candidates.write_text("theirs\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        _arms(tmp_path, ScriptedSend)
    assert candidates.read_text(encoding="utf-8") == "theirs\n"
    assert not (tmp_path / "calls.jsonl").exists()


@pytest.mark.parametrize("fault", ["fdopen", "header"])
def test_a_candidates_file_whose_setup_fails_is_removed(tmp_path, monkeypatch, fault):
    def refuse(*args, **kwargs):
        raise OSError("disk full")

    if fault == "fdopen":
        monkeypatch.setattr(holdout_candidates.os, "fdopen", refuse)
    else:
        monkeypatch.setattr(CandidateFile, "_write", refuse)
    path = tmp_path / "candidates.jsonl"
    with pytest.raises(OSError, match="disk full"):
        CandidateFile(path, Origin("e1", GRADED_DATA, {}), SETTINGS)
    assert not path.exists()


SCHEMA_1_HEADER: Final = {
    "kind": "header",
    "releases": {"HP": "a" * 64, "MONDO": "b" * 64},
    "run": "e1",
    "schema": 1,
    "settings": dataclasses.asdict(SETTINGS) | {"guidance": str(SETTINGS.guidance)},
    "uci": UCI_HEART_DISEASE.sha256,
}
"""A schema-1 header, as `e1-4` wrote: UCI's archive digest in place of a frame."""


def test_a_schema_1_file_reads_with_its_uci_digest_checked():
    head = json.dumps(SCHEMA_1_HEADER).encode() + b"\n"
    found = read(head + json.dumps(LINE).encode() + b"\n")
    assert found.header["schema"] == 1
    assert found.header["uci"] == UCI_HEART_DISEASE.sha256
    assert len(found.candidates) == 1
    wrong = json.dumps({**SCHEMA_1_HEADER, "uci": "c" * 64}).encode() + b"\n"
    with pytest.raises(CandidatesFormatError, match="uci"):
        read(wrong)
    extra = json.dumps({**SCHEMA_1_HEADER, "frame": "uci"}).encode() + b"\n"
    with pytest.raises(CandidatesFormatError, match="header"):
        read(extra)
