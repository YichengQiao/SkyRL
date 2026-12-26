"""Regression tests for layer-wise FSDP LoRA export on CPU."""

import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from transformers import LlamaConfig, LlamaForCausalLM

from skyrl.backends.skyrl_train.distributed.fsdp_utils import layered_summon_lora_params


def test_layered_lora_export_matches_peft():
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
    )
    model = get_peft_model(LlamaForCausalLM(config), LoraConfig(r=2, target_modules=["q_proj", "v_proj"]))
    with torch.no_grad():
        for i, (name, param) in enumerate(model.named_parameters()):
            if "lora_B" in name:
                param.fill_(i + 1)

    expected = get_peft_model_state_dict(model)
    assert len(expected) == 8  # Two layers, two projections, and A/B for each.
    torch.testing.assert_close(dict(layered_summon_lora_params(model)), expected, rtol=0, atol=0)
