"""Both FSDP adapter writers should round-trip PEFT module selectors."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch
from peft import LoraConfig, TaskType

from skyrl.backends.skyrl_train.distributed import fsdp_utils
from skyrl.backends.skyrl_train.distributed.fsdp_strategy import FSDPStrategy
from skyrl.backends.skyrl_train.workers.fsdp.fsdp_worker import FSDPPolicyWorkerBase
from skyrl.train.config import FSDPConfig


@pytest.mark.parametrize("writer", ["checkpoint", "sync"])
@pytest.mark.parametrize(
    "targets,excluded,task_type",
    [
        (r".*\.self_attn\.(q_proj|v_proj)", None, TaskType.CAUSAL_LM),
        (["q_proj", "v_proj"], ["model.layers.0.self_attn.v_proj"], TaskType.CAUSAL_LM),
        (["q_proj", "v_proj"], r".*vision_tower.*", "CAUSAL_LM"),
    ],
    ids=["regex-targets", "list-exclusions", "string-task-type"],
)
def test_lora_module_selectors_round_trip(tmp_path, monkeypatch, writer, targets, excluded, task_type):
    config = LoraConfig(task_type=task_type, target_modules=targets, exclude_modules=excluded)
    model = SimpleNamespace(peft_config={"default": config})
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(fsdp_utils, "layered_summon_lora_params", lambda module: {})
    monkeypatch.setattr(fsdp_utils, "collect_lora_params", lambda module: {})

    if writer == "checkpoint":
        FSDPStrategy(FSDPConfig())._save_lora_adapters(model, str(tmp_path))
        path = tmp_path / "lora_adapter"
    else:
        worker = SimpleNamespace(model=SimpleNamespace(model=model), _is_multimodal_lm_only=False)
        asyncio.run(FSDPPolicyWorkerBase._save_lora_adapters_and_sync(worker, model, str(tmp_path), AsyncMock()))
        path = tmp_path

    restored = LoraConfig.from_pretrained(path, local_files_only=True)
    assert restored.target_modules == config.target_modules
    assert restored.exclude_modules == config.exclude_modules
    assert restored.task_type == config.task_type
