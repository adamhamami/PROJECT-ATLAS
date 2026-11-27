"""Guarded QLoRA runner; no training or model promotion is implicit."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from atlas.learning.dataset import TrainingDatasetValidator
from atlas.learning.preflight import FineTunePreflight

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class QLoRARunReport:
    status: str
    artifact_path: str | None
    preflight: dict[str, Any]
    dataset: dict[str, Any]
    notes: tuple[str, ...]


class QLoRARunner:
    def run(
        self,
        dataset_path: Path | str,
        output_dir: Path | str,
        *,
        base_model: str,
        minimum_examples: int = 100,
    ) -> QLoRARunReport:
        dataset_file = Path(dataset_path)
        output = Path(output_dir)
        if not dataset_file.is_file():
            raise FileNotFoundError(dataset_file)
        if not base_model.strip():
            raise ValueError("base_model is required")
        if minimum_examples < 1:
            raise ValueError("minimum_examples must be positive")

        dataset_report = TrainingDatasetValidator().validate(dataset_file)
        dataset = dataset_report.to_dict()
        preflight_report = FineTunePreflight().run()
        preflight = preflight_report.to_dict()

        if dataset_report.valid_rows < minimum_examples:
            return QLoRARunReport(
                status="BLOCKED_INSUFFICIENT_TRAINING_DATA",
                artifact_path=None,
                preflight=preflight,
                dataset=dataset,
                notes=(
                    f"At least {minimum_examples} validated examples are required; "
                    f"found {dataset_report.valid_rows}.",
                ),
            )
        if preflight_report.status != "POC_REQUIRED":
            return QLoRARunReport(
                status="BLOCKED_PREFLIGHT",
                artifact_path=None,
                preflight=preflight,
                dataset=dataset,
                notes=("Hardware or resource preflight did not pass.",),
            )

        missing = self._missing_finetuning_modules()
        if missing:
            return QLoRARunReport(
                status="BLOCKED_MISSING_DEPENDENCIES",
                artifact_path=None,
                preflight=preflight,
                dataset=dataset,
                notes=(f"Missing fine-tuning modules: {', '.join(missing)}.",),
            )

        output.mkdir(parents=True, exist_ok=True)
        try:
            artifact = self._train(dataset_file, output, base_model)
        except Exception as exc:
            logger.exception("qlora_training_failed")
            return QLoRARunReport(
                status="FAILED_TRAINING",
                artifact_path=None,
                preflight=preflight,
                dataset=dataset,
                notes=(f"{type(exc).__name__}: {exc}",),
            )
        return QLoRARunReport(
            status="TRAINED_NOT_PROMOTED",
            artifact_path=str(artifact.resolve()),
            preflight=preflight,
            dataset=dataset,
            notes=("Training completed, but no model registry promotion occurred.",),
        )

    @staticmethod
    def _missing_finetuning_modules() -> list[str]:
        import importlib.util

        return [
            name
            for name in ("transformers", "datasets", "accelerate", "peft", "trl", "bitsandbytes")
            if importlib.util.find_spec(name) is None
        ]

    @staticmethod
    def _train(dataset_path: Path, output_dir: Path, base_model: str) -> Path:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            TrainingArguments,
        )
        from trl import SFTTrainer

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for this guarded QLoRA run")

        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=quantization,
            device_map="auto",
            trust_remote_code=True,
        )
        model = prepare_model_for_kbit_training(model)

        lora = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        dataset = load_dataset("json", data_files=str(dataset_path), split="train")

        def formatting(example: dict[str, Any]) -> str:
            return (
                f"### Instruction:\n{example['instruction']}\n\n### Response:\n{example['output']}"
            )

        training_args = TrainingArguments(
            output_dir=str(output_dir),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            num_train_epochs=1,
            bf16=torch.cuda.is_bf16_supported(),
            fp16=not torch.cuda.is_bf16_supported(),
            logging_steps=10,
            save_strategy="epoch",
            report_to="none",
        )
        trainer = SFTTrainer(
            model=model,
            train_dataset=dataset,
            peft_config=lora,
            formatting_func=formatting,
            args=training_args,
        )
        trainer.train()
        trainer.save_model(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))
        (output_dir / "atlas_qlora_manifest.json").write_text(
            json.dumps(
                {"base_model": base_model, "status": "TRAINED_NOT_PROMOTED"},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return output_dir
