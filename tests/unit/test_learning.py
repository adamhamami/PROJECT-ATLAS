from pathlib import Path

import pytest

from atlas.learning.dataset import TrainingDatasetValidator
from atlas.learning.feedback import FeedbackStore
from atlas.learning.model_registry import ModelRegistry
from atlas.learning.preflight import FineTunePreflight
from atlas.learning.qlora_runner import QLoRARunner


def test_feedback_requires_review_before_training_candidate(tmp_path: Path) -> None:
    store = FeedbackStore(tmp_path / "atlas.sqlite3")
    feedback_id = store.submit(
        "session-1",
        2,
        run_id="run-1",
        category="accuracy",
        prompt="What is the correct RAG architecture?",
        comment="Correct the answer",
        corrected_answer="Validated correction",
    )
    assert store.accepted_training_examples() == []
    store.decide(feedback_id, accept=True)
    examples = store.accepted_training_examples()
    assert len(examples) == 1
    assert examples[0]["output"] == "Validated correction"
    with pytest.raises(ValueError, match="already been reviewed"):
        store.decide(feedback_id, accept=True)


def test_rejected_feedback_is_not_exported(tmp_path: Path) -> None:
    store = FeedbackStore(tmp_path / "atlas.sqlite3")
    feedback_id = store.submit("session-1", 1, prompt="Prompt", corrected_answer="Do not train")
    store.decide(feedback_id, accept=False)
    assert store.accepted_training_examples() == []


def test_dataset_validator_detects_duplicates_secrets_and_invalid_rows(tmp_path: Path) -> None:
    dataset = tmp_path / "train.jsonl"
    dataset.write_text(
        "\n".join(
            [
                '{"instruction":"Explain RAG","output":"Retrieve and generate"}',
                '{"instruction":"Explain RAG","output":"Retrieve and generate"}',
                '{"instruction":"Use token","output":"api_key=abcdefghijklmno"}',
                "{invalid json}",
                '{"instruction":"","output":"empty prompt"}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    report = TrainingDatasetValidator().validate(dataset)
    assert report.total_rows == 5
    assert report.valid_rows == 1
    assert report.duplicate_rows == 1
    assert report.rejected_rows == 3
    assert {issue.code for issue in report.issues} == {
        "duplicate",
        "possible_secret",
        "invalid_json",
        "missing_fields",
    }


def test_dataset_validator_accepts_chat_messages(tmp_path: Path) -> None:
    dataset = tmp_path / "messages.jsonl"
    dataset.write_text(
        '{"messages":[{"role":"user","content":"Question"},{"role":"assistant","content":"Answer"}]}\n',
        encoding="utf-8",
    )
    report = TrainingDatasetValidator().validate(dataset)
    assert report.valid_rows == 1
    assert report.rejected_rows == 0


def test_model_registry_requires_evaluation_and_user_approval_and_can_rollback(
    tmp_path: Path,
) -> None:
    registry = ModelRegistry(tmp_path / "atlas.sqlite3")
    first = registry.register_candidate("qwen3-8b", "qwen3-stable", "Qwen3 8B", "Q4_K_M")
    registry.record_evaluation(first, True, {"faithfulness": 0.91})
    with pytest.raises(PermissionError, match="user approval"):
        registry.promote(first, user_approved=False)
    registry.promote(first, user_approved=True)
    assert registry.get_stable("qwen3-8b")["model_id"] == first

    second = registry.register_candidate("qwen3-8b", "qwen3-candidate", "Qwen3 8B", "Q4_K_M")
    with pytest.raises(ValueError, match="evaluated candidate"):
        registry.promote(second, user_approved=True)
    registry.record_evaluation(second, True, {"faithfulness": 0.94})
    registry.promote(second, user_approved=True)
    assert registry.get_stable("qwen3-8b")["model_id"] == second
    restored = registry.rollback("qwen3-8b", user_approved=True)
    assert restored["model_id"] == first
    assert registry.get_model(second)["status"] == "archived"


def test_model_registry_hashes_artifacts(tmp_path: Path) -> None:
    artifact = tmp_path / "model.bin"
    artifact.write_bytes(b"model bytes")
    registry = ModelRegistry(tmp_path / "atlas.sqlite3")
    model_id = registry.register_candidate("family", "candidate", "base", "Q4", artifact)
    assert registry.get_model(model_id)["artifact_sha256"]


def test_model_registry_rejects_artifact_changed_after_registration(tmp_path: Path) -> None:
    artifact = tmp_path / "model.bin"
    artifact.write_bytes(b"original model bytes")
    registry = ModelRegistry(tmp_path / "atlas.sqlite3")
    model_id = registry.register_candidate("family", "candidate", "base", "Q4", artifact)
    artifact.write_bytes(b"tampered model bytes")
    with pytest.raises(ValueError, match="changed after registration"):
        registry.record_evaluation(model_id, True, {"quality": 1.0})


def test_model_registry_rechecks_artifact_before_promotion(tmp_path: Path) -> None:
    artifact = tmp_path / "model.bin"
    artifact.write_bytes(b"model bytes")
    registry = ModelRegistry(tmp_path / "atlas.sqlite3")
    model_id = registry.register_candidate("family", "candidate", "base", "Q4", artifact)
    registry.record_evaluation(model_id, True, {"quality": 1.0})
    artifact.write_bytes(b"changed after evaluation")
    with pytest.raises(ValueError, match="changed after registration"):
        registry.promote(model_id, user_approved=True)


def test_finetuning_preflight_blocks_when_gpu_telemetry_is_missing(monkeypatch) -> None:
    monkeypatch.setattr("atlas.learning.preflight.shutil.which", lambda _name: None)
    monkeypatch.setattr(FineTunePreflight, "_available_ram_gb", staticmethod(lambda: 9.0))
    report = FineTunePreflight().run()
    assert report.status == "BLOCKED_NO_GPU_TELEMETRY"
    assert report.gpu_visible is False
    assert report.ram_available_gb == 9.0


def test_finetuning_preflight_only_returns_poc_required_after_resource_checks(monkeypatch) -> None:
    import subprocess

    monkeypatch.setattr(
        "atlas.learning.preflight.shutil.which", lambda _name: "/usr/bin/nvidia-smi"
    )
    monkeypatch.setattr(FineTunePreflight, "_available_ram_gb", staticmethod(lambda: 10.0))
    monkeypatch.setattr(
        "atlas.learning.preflight.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, "8192, 7800\n", ""),
    )
    report = FineTunePreflight().run()
    assert report.status == "POC_REQUIRED"
    assert report.gpu_total_gb == 8.0
    assert report.gpu_free_gb > 7.0
    assert any("proof-of-concept" in note for note in report.notes)


def test_accepted_feedback_without_original_prompt_is_not_a_training_example(
    tmp_path: Path,
) -> None:
    store = FeedbackStore(tmp_path / "atlas.sqlite3")
    feedback_id = store.submit("session-1", 3, corrected_answer="A correction without a prompt")
    store.decide(feedback_id, accept=True)
    assert store.accepted_training_examples() == []


def test_qlora_runner_blocks_without_enough_valid_examples(tmp_path: Path) -> None:
    dataset = tmp_path / "train.jsonl"
    dataset.write_text(
        '{"instruction":"What is RAG?","output":"Retrieval augmented generation"}\n',
        encoding="utf-8",
    )
    report = QLoRARunner().run(
        dataset,
        tmp_path / "output",
        base_model="qwen-test",
        minimum_examples=100,
    )
    assert report.status == "BLOCKED_INSUFFICIENT_TRAINING_DATA"
    assert report.artifact_path is None
