"""Check the quick_run CLI exit status with lightweight stand-in commands."""

import shutil
import subprocess
import sys

import pytest

from tools import quick_run


@pytest.fixture()
def project(tmp_path):
    for folder in ("tools", "manual", "gleamlm/inference", "data/nano/pretrain"):
        (tmp_path / folder).mkdir(parents=True)
    shutil.copy(quick_run.__file__, tmp_path / "tools/quick_run.py")
    for package in ("tools", "gleamlm", "gleamlm/inference"):
        (tmp_path / package / "__init__.py").touch()
    for split in ("train", "valid"):
        (tmp_path / f"data/nano/pretrain/{split}.txt").write_text("sample\n", encoding="utf-8")
    for path, stage in [
        ("manual/pretrain.py", "train"),
        ("tools/eval_runner.py", "eval"),
        ("gleamlm/inference/cli.py", "generate"),
    ]:
        (tmp_path / path).write_text(
            "from pathlib import Path\n"
            "with open('stages', 'a') as f:\n"
            f"    print('{stage}', file=f)\n"
            f"if Path('fail_{stage}').exists(): raise SystemExit(7)\n",
            encoding="utf-8",
        )
    return tmp_path


def invoke(root, *args):
    return subprocess.run(
        [sys.executable, str(root / "tools/quick_run.py"), "--conda_env", "", *args],
        cwd=root,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )


@pytest.mark.parametrize(
    ("args", "failure", "expected"),
    [
        (["--level", "1"], "train", ["train"]),
        (["--level", "2"], "eval", ["train", "eval"]),
        (["--level", "3"], "generate", ["train", "eval", "generate"]),
        (["--verify_only"], "eval", ["eval"]),
        (["--verify_only"], "generate", ["eval", "generate"]),
        (["--level", "1"], None, ["train", "eval", "generate"]),
    ],
)
def test_exit_status_and_stage_order(project, args, failure, expected):
    if failure:
        (project / f"fail_{failure}").touch()
    roots = [project / "data/smoke_splits", project / "checkpoints_smoke"]
    for root in roots:
        root.mkdir()
        (root / "keep").touch()
    result = invoke(project, *args)
    assert result.returncode == (7 if failure else 0), result.stderr
    assert (project / "stages").read_text().splitlines() == expected
    for root in roots:
        assert list(root.iterdir()) == [root / "keep"]


@pytest.mark.parametrize("content", [None, "", "  \n"])
def test_bad_input_stops_before_training(project, content):
    valid = project / "data/nano/pretrain/valid.txt"
    if content is None:
        valid.unlink()
    else:
        valid.write_text(content, encoding="utf-8")
    result = invoke(project)
    assert result.returncode != 0
    assert "valid.txt" in result.stderr
    assert not (project / "stages").exists()
