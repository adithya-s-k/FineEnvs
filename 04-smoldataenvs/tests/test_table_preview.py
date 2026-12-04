from __future__ import annotations

import json
import subprocess
import sys

import pytest

from test_smoldataenvs_scripts import load_script


def run_preview_code(rollout, cwd, files) -> str:
    code = f"FILES = {files!r}\n{rollout.PREVIEW_CODE}"
    return subprocess.run([sys.executable, "-c", code], cwd=cwd, capture_output=True, text=True, check=True).stdout


def test_preview_code_shows_columns_dtypes_and_first_three_rows(tmp_path):
    pytest.importorskip("pandas")
    rollout = load_script("rollout")
    long_name = "North-" + "x" * 60
    (tmp_path / "sales.csv").write_text(
        "region,units,price\n"
        f"{long_name},3,1.5\n"
        "South,4,2.25\n"
        "East,5,3.0\n"
        "West,6,4.75\n"
    )
    (tmp_path / "notes.txt").write_text("not a table\n")
    (tmp_path / "extra.tsv").write_text("a\tb\n1\tx\n")

    out = run_preview_code(rollout, tmp_path, ["sales.csv", "notes.txt"])
    assert "sales.csv: 4 rows, 3 columns" in out
    assert "region (" in out and "units (int64)" in out and "price (float64)" in out
    assert "South,4,2.25" in out and "East,5,3.0" in out
    assert "West" not in out  # only the first three rows
    assert long_name[:40] in out and long_name[:41] not in out
    assert "notes.txt" not in out and "extra.tsv" not in out  # only the task's own tables

    # no file list: everything staged, and a TSV keeps its tabs
    out = run_preview_code(rollout, tmp_path, [])
    assert "extra.tsv: 1 rows, 2 columns" in out
    assert "a\tb\n1\tx" in out
    assert "sales.csv" in out and "notes.txt" not in out


def test_runner_preview_sends_the_file_list_caps_the_text_and_survives_a_dead_sandbox(monkeypatch):
    rollout = load_script("rollout")
    runner = rollout.SandboxRunner()
    sent = []

    def run(bucket_prefix, code):
        sent.append((bucket_prefix, code))
        return "x" * (rollout.PREVIEW_CHARS + 50), ""

    monkeypatch.setattr(runner, "run", run)
    out = runner.preview("bucket/a", ("a.csv",))
    assert sent[0][0] == "bucket/a"
    assert sent[0][1].startswith("FILES = ['a.csv']\n")
    assert out == "x" * rollout.PREVIEW_CHARS + "\n... (cut)"

    def dead(bucket_prefix, code):
        raise rollout.SandboxUnavailable("gone")

    monkeypatch.setattr(runner, "run", dead)
    assert runner.preview("bucket/a", ("a.csv",)) == ""


def test_previews_are_pulled_once_per_bucket_and_only_extend_the_prompt():
    rollout = load_script("rollout")
    rows = [
        {"question": "Q1?", "bucket_prefix": "b", "files": ["t.csv"]},
        {"question": "Q2?", "bucket_prefix": "a", "files": ["s.csv"]},
        {"question": "Q3?", "bucket_prefix": "b", "files": ["t.csv"]},
    ]

    class Runner:
        calls = []

        def preview(self, bucket_prefix, files):
            self.calls.append((bucket_prefix, files))
            return f"{files[0]}: 2 rows, 1 columns"

    previews = rollout.table_previews(Runner(), rows)
    assert Runner.calls == [("a", ("s.csv",)), ("b", ("t.csv",))]

    row = rows[0]
    plain = rollout.build_prompt(row)[-1]["content"]
    shown = rollout.build_prompt(row, previews[rollout.preview_key(row)])[-1]["content"]
    assert "What pandas reads" not in plain
    assert shown.replace(
        "\n\nWhat pandas reads from them (column dtypes, then the first 3 rows):\nt.csv: 2 rows, 1 columns", ""
    ) == plain
    assert shown.index("- t.csv") < shown.index("t.csv: 2 rows") < shown.index("Write one Python program")


def test_eval_defaults_to_the_verified_split(monkeypatch):
    monkeypatch.delenv("SPLIT", raising=False)
    assert load_script("eval_pass1").SPLIT == "eval_verified"


def test_eval_with_schema_preview_records_it_and_previews_every_task(tmp_path, monkeypatch):
    eval_pass1 = load_script("eval_pass1")
    rows = [
        {"task_id": f"t{i}", "difficulty_tier": "easy", "answer": "A", "reward_mode": "exact", "atol": 0.0,
         "rtol": 0.0, "bucket_prefix": f"p{i}", "files": ["d.csv"], "question": "q"}
        for i in range(2)
    ]

    class FakeDatasetModule:
        @staticmethod
        def load_dataset(dataset, split):
            return rows

    previewed = []

    class Runner:
        def preview(self, bucket_prefix, files):
            previewed.append(bucket_prefix)
            return "d.csv: 1 rows, 1 columns"

        def close(self):
            pass

    out_path = tmp_path / "eval_results.json"
    monkeypatch.setitem(sys.modules, "datasets", FakeDatasetModule)
    monkeypatch.setattr(eval_pass1, "SCHEMA_PREVIEW", True)
    monkeypatch.setattr(eval_pass1, "SandboxRunner", Runner)
    monkeypatch.setattr(eval_pass1, "rollout", lambda runner, row, completion: {"reward": 1.0, "ran": 1.0,
                                                                               "prediction": "A", "stderr": ""})
    monkeypatch.setattr(eval_pass1.sys, "argv", ["eval_pass1.py", "--dry-run"])
    monkeypatch.setenv("DRY_RUN_TASKS", "2")
    monkeypatch.setattr(eval_pass1, "OUT", str(out_path))

    eval_pass1.main()

    assert previewed == ["p0", "p1"]
    assert json.loads(out_path.read_text())["summary"]["schema_preview"] is True
