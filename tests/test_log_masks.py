"""`tests._log_masks`: a volatile field masked only at a word boundary, and the CLI's diff."""

from __future__ import annotations

from tests._log_masks import main, masked


def test_a_volatile_field_is_masked_only_at_a_word_boundary():
    assert masked(["fit pid=42 rapid=5 seconds=1.5"]) == ["fit pid=X rapid=5 seconds=X"]


def test_main_prints_the_diff_of_two_logs(tmp_path, capsys):
    first, second = tmp_path / "a.log", tmp_path / "b.log"
    first.write_text("2026-12-17 10:00:00,001 INFO bko.evaluate: holdout=0 rows=3\n")
    second.write_text("2026-12-17 11:00:00,002 INFO bko.evaluate: holdout=0 rows=4\n")
    assert main([str(first), str(second)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "-holdout=0 rows=3" in lines
    assert "+holdout=0 rows=4" in lines


def test_main_prints_nothing_for_logs_that_differ_only_in_volatile_fields(tmp_path, capsys):
    first, second = tmp_path / "a.log", tmp_path / "b.log"
    first.write_text("2026-12-17 10:00:00,001 INFO bko.evaluate: holdout=0 seconds=1.0\n")
    second.write_text("2026-12-17 11:00:00,002 INFO bko.evaluate: holdout=0 seconds=2.0\n")
    assert main([str(first), str(second)]) == 0
    assert capsys.readouterr().out == ""
