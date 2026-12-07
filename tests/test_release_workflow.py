import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from rava.utils.evaluation import question_and_label, resolve_image, score_records

spec = importlib.util.spec_from_file_location("prepare", Path(__file__).parents[1] / "scripts/prepare.py")
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


def test_assets_must_be_external(tmp_path):
    assert prepare.external_path(tmp_path) == tmp_path.resolve()
    with pytest.raises(ValueError):
        prepare.external_path(prepare.REPOSITORY / "models")


def test_external_path_resolves_symlinks(tmp_path):
    link = tmp_path / "repo-link"
    link.symlink_to(prepare.REPOSITORY, target_is_directory=True)
    with pytest.raises(ValueError):
        prepare.external_path(link / "models")


def test_model_shards_checked(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": "part.safetensors"}}))
    with pytest.raises(ValueError):
        prepare.model_files(tmp_path)
    (tmp_path / "part.safetensors").write_bytes(b"test fixture only")
    prepare.model_files(tmp_path)


def test_reference_never_enters_prompt():
    messages, label = question_and_label(
        {
            "messages": [
                {"role": "user", "content": "<image>Question?"},
                {"role": "assistant", "content": "SECRET_REFERENCE"},
            ],
            "images": ["data/images/x.png"],
        }
    )
    assert label == "SECRET_REFERENCE"
    assert "SECRET_REFERENCE" not in str(messages)
    assert [m["role"] for m in messages] == ["user"]


def test_image_path_layout_and_traversal(tmp_path):
    (tmp_path / "images").mkdir()
    image = tmp_path / "images/x.png"
    image.write_bytes(b"fixture")
    assert resolve_image(tmp_path, "./data/images/x.png") == image
    assert resolve_image(tmp_path, "images/x.png") == image
    with pytest.raises(ValueError):
        resolve_image(tmp_path, "../private.png")


def test_mean_accuracy_and_failed_outputs():
    rows = [
        {"id": q, "run": r, "predict": prediction, "label": "yes"}
        for q, r, prediction in [(0, 0, "yes"), (0, 1, ""), (1, 0, "no"), (1, 1, "yes")]
    ]
    result = score_records(rows, 2, scorer=lambda p, y: float(p == y))
    assert result["avg_mean_accuracy"] == 0.5
    assert result["empty_outputs"] == 1
    assert result["questions"] == 2
    assert result["run_accuracy_percent"] == [50, 50]
    with pytest.raises(ValueError):
        score_records(rows[:-1], 2, scorer=lambda p, y: float(p == y))
    with pytest.raises(ValueError):
        score_records(rows + [rows[0]], 2, scorer=lambda p, y: float(p == y))


def test_single_repeat_no_standard_deviation():
    result = score_records([{"id": 0, "run": 0, "predict": "x", "label": "x"}], 1, scorer=lambda p, y: float(p == y))
    assert result["run_std_percent"] is None


def test_missing_resume_checkpoint_fails(tmp_path):
    from rava.trainer.config import TrainerConfig

    config = TrainerConfig(load_checkpoint_path=str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="Resume checkpoint"):
        config.post_init()


def test_download_locks_revisions_without_network(tmp_path, monkeypatch):
    calls = []

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        destination = Path(kwargs["local_dir"])
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "config.json").write_text("{}")
        (destination / "model.safetensors").write_bytes(b"fixture, not model weights")

    hub = SimpleNamespace(
        HfApi=lambda: SimpleNamespace(repo_info=lambda **kwargs: SimpleNamespace(sha=kwargs["revision"])),
        snapshot_download=snapshot_download,
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    args = SimpleNamespace(
        root=str(tmp_path), model_size="4", model_revision="sha1", train_revision="sha2", validation_revision="sha3"
    )
    prepare.download(args)
    assert [call["revision"] for call in calls] == ["sha1", "sha2", "sha3"]
    assert "export MODEL_PATH=" in (tmp_path / "paths-4b.env").read_text()
    args.model_revision = "changed"
    with pytest.raises(ValueError, match="fresh external root"):
        prepare.download(args)
