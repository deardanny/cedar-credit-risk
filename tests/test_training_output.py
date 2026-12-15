"""Output protection checks that stop before data loading or model fitting."""
from pathlib import Path
from unittest.mock import patch

import pytest

from cedar.train import train


@pytest.mark.parametrize("existing", ["partial", "complete", "empty", "file", "symlink", "dangling_symlink"])
def test_existing_output_is_rejected_without_touching_data(tmp_path, existing):
    output = tmp_path / "run"
    if existing in {"partial", "complete"}:
        artifacts = output / "artifacts"
        artifacts.mkdir(parents=True)
        (artifacts / "splits.csv").write_text("previous experiment\n")
        if existing == "complete":
            (artifacts / "manifest.json").write_text("{}")
    elif existing == "empty":
        output.mkdir()
    elif existing == "file":
        output.write_text("existing file\n")
    else:
        target = tmp_path / "target"
        if existing == "symlink":
            target.mkdir()
            (target / "keep.txt").write_text("keep this file\n")
        output.symlink_to(target, target_is_directory=True)

    before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with patch("cedar.train.load_data", side_effect=AssertionError("Data accessed before output validation")) as load_data:
        with pytest.raises(ValueError, match="new --output directory"):
            train(Path("unused.csv"), output)
        load_data.assert_not_called()
    after = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert after == before
    if existing in {"symlink", "dangling_symlink"}:
        assert output.is_symlink()


def test_new_output_reaches_data_loading(tmp_path):
    output = tmp_path / "new-parent" / "run"
    with patch("cedar.train.load_data", side_effect=RuntimeError("stop before training")) as load_data:
        with pytest.raises(RuntimeError, match="stop before training"):
            train(Path("unused.csv"), output)
    load_data.assert_called_once_with(Path("unused.csv"))
    assert (output / "artifacts").is_dir()
