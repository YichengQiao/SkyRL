import pytest
import torch
from peft import (
    AutoPeftModelForCausalLM,
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
)
from transformers import (
    AutoModelForCausalLM,
    Gemma4Config,
    Gemma4ForConditionalGeneration,
    LlamaConfig,
)

from skyrl.backends.skyrl_train.distributed import fsdp_strategy
from skyrl.backends.skyrl_train.workers.model_wrapper import (
    HFModelWrapper,
    pad_input,
    unpad_input,
)
from skyrl.train.config import FSDPConfig


@pytest.fixture
def input_ids():
    return torch.tensor(
        [[0, 0, 10, 12, 13, 14, 15, 17, 0, 0, 0], [0, 14, 6, 4, 50, 20, 18, 19, 21, 22, 23]], dtype=torch.long
    )


@pytest.fixture
def attention_mask():
    return torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0], [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)


@pytest.fixture
def position_ids(attention_mask):
    pos_ids = torch.cumsum(attention_mask, dim=1) - 1
    pos_ids.masked_fill_(attention_mask == 0, 1)
    return pos_ids


def test_flash_attention_sequence_packing(input_ids, attention_mask, position_ids):
    input_ids_packed, nnz_indices, _, _, _ = unpad_input(input_ids.unsqueeze(-1), attention_mask=attention_mask)
    input_ids_packed = input_ids_packed.transpose(0, 1)
    position_ids_packed, _, _, _, _ = unpad_input(position_ids.unsqueeze(-1), attention_mask=attention_mask)
    position_ids_packed = position_ids_packed.transpose(0, 1)

    # (1, nnz)
    expected_input_ids_packed = torch.tensor(
        [[10, 12, 13, 14, 15, 17, 14, 6, 4, 50, 20, 18, 19, 21, 22, 23]], dtype=torch.long
    )
    # (1, nnz)
    expected_position_ids_packed = torch.tensor([[0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]], dtype=torch.long)
    # (nnz,)
    expected_nnz_indices = torch.tensor([2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], dtype=torch.int64)

    assert torch.equal(expected_input_ids_packed, input_ids_packed)
    assert torch.equal(expected_position_ids_packed, position_ids_packed)
    assert torch.equal(nnz_indices, expected_nnz_indices)


def test_flash_attention_sequence_unpacking(input_ids, attention_mask, position_ids):
    # pack
    input_ids_packed, nnz_indices, _, _, _ = unpad_input(input_ids.unsqueeze(-1), attention_mask=attention_mask)
    input_ids_packed = input_ids_packed.transpose(0, 1)
    position_ids_packed, _, _, _, _ = unpad_input(position_ids.unsqueeze(-1), attention_mask=attention_mask)
    position_ids_packed = position_ids_packed.transpose(0, 1)

    # unpack
    # add padding back - postprocess logits to be compatible with original tensors
    batch_size, seqlen = attention_mask.shape
    # (nnz, 1) -> (batch_size, seqlen, 1)
    unpacked_input_ids = pad_input(
        input_ids_packed.transpose(0, 1), indices=nnz_indices, batch=batch_size, seqlen=seqlen
    )
    unpacked_position_ids = pad_input(
        position_ids_packed.transpose(0, 1), indices=nnz_indices, batch=batch_size, seqlen=seqlen
    )
    unpacked_input_ids = unpacked_input_ids.squeeze(-1)
    unpacked_position_ids = unpacked_position_ids.squeeze(-1)

    assert torch.equal(unpacked_input_ids, input_ids)
    # mask out the attention mask because the padding value used can differ
    assert torch.equal(unpacked_position_ids * attention_mask, position_ids * attention_mask)


@pytest.mark.parametrize("bf16", [True, False])
def test_meta_init_keeps_non_persistent_buffers_fp32(bf16: bool) -> None:
    """Meta-init casts params and persistent buffers to the target dtype while leaving
    non-persistent buffers (rotary `inv_freq`) at fp32."""
    target_dtype = torch.bfloat16 if bf16 else torch.float32
    wrapper = HFModelWrapper(
        "llamafactory/tiny-random-Llama-3",  # any model with a rotary `inv_freq` buffer
        bf16=bf16,
        meta_init=True,  # We're exercising the non-rank-0 meta path
    )

    for name, param in wrapper.model.named_parameters():
        assert param.dtype == target_dtype, f"param {name} is {param.dtype}, expected {target_dtype}"

    inv_freq_seen = False
    for name, buf in wrapper.model.named_non_persistent_buffers():
        assert buf.dtype == torch.float32, f"non-persistent buffer {name} is {buf.dtype}, expected fp32"
        if name.endswith("inv_freq"):
            inv_freq_seen = True
    assert inv_freq_seen, "expected at least one inv_freq buffer in the model"


@pytest.fixture
def gemma4_source(tmp_path):
    config = Gemma4Config(
        text_config=dict(
            vocab_size=64,
            vocab_size_per_layer_input=64,
            hidden_size_per_layer_input=8,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            layer_types=["sliding_attention", "full_attention"],
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            global_head_dim=16,
        ),
        vision_config=dict(
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=16,
            position_embedding_size=32,
            use_clipped_linears=True,
        ),
        audio_config=dict(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, output_proj_dims=32),
    )
    source = Gemma4ForConditionalGeneration(config)
    source.save_pretrained(tmp_path)
    return source


def test_gemma4_language_model_only(tmp_path, gemma4_source):
    """Load just the text backbone on both paths and round-trip a standalone text checkpoint."""
    source = gemma4_source
    text = HFModelWrapper(str(tmp_path), language_model_only=True, bf16=False).model
    assert text.config.model_type == "gemma4_text"
    torch.testing.assert_close(text.model.state_dict(), source.model.language_model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(text.lm_head.weight, source.lm_head.weight, rtol=0, atol=0)

    meta = HFModelWrapper(str(tmp_path), language_model_only=True, bf16=False, meta_init=True).model
    assert meta.state_dict().keys() == text.state_dict().keys()
    assert all(p.is_meta for p in meta.parameters())

    text.save_pretrained(tmp_path / "text")
    reloaded = AutoModelForCausalLM.from_pretrained(tmp_path / "text", use_kernels=False)
    torch.testing.assert_close(reloaded.state_dict(), text.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("standalone,with_head", [(False, False), (False, True), (True, False)])
def test_gemma4_text_lora_roundtrip(tmp_path, gemma4_source, monkeypatch, standalone, with_head):
    """An adapter must reload against its recorded base without adding adapters to the towers."""
    base = tmp_path
    if standalone:
        base = tmp_path / "text"
        HFModelWrapper(str(tmp_path), language_model_only=True, bf16=False).model.save_pretrained(base)
    targets = ["q_proj", "v_proj", "lm_head"] if with_head else ["q_proj", "v_proj"]
    model = HFModelWrapper(
        str(base), language_model_only=True, bf16=False, lora_rank=2, lora_alpha=4, target_modules=targets
    ).model.eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.fill_(0.1)
    expected = get_peft_model_state_dict(model)
    monkeypatch.setattr(fsdp_strategy.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(fsdp_strategy.dist, "barrier", lambda: None)
    fsdp_strategy.FSDPStrategy(FSDPConfig())._save_lora_adapters(model, str(tmp_path))

    reloaded = AutoPeftModelForCausalLM.from_pretrained(str(tmp_path / "lora_adapter")).eval()
    assert model.peft_config["default"].target_modules == set(targets)
    actual = {
        name.replace(".model.language_model.", ".model."): value
        for name, value in get_peft_model_state_dict(reloaded).items()
    }
    assert sum(".lora_" in key for key in expected) == (10 if with_head else 8)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    tokens = torch.tensor([[2, 12, 7, 8]])
    with torch.no_grad():
        torch.testing.assert_close(reloaded(tokens).logits, model(tokens).logits)


@pytest.mark.parametrize("tied,lora_head", [(False, False), (True, False), (True, True)])
def test_fsdp_init_preserves_embedding_ties(monkeypatch, tied, lora_head):
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=1,
        num_attention_heads=2,
        tie_word_embeddings=tied,
    )
    model = AutoModelForCausalLM.from_config(config)
    if lora_head:
        model = get_peft_model(model, LoraConfig(r=2, target_modules=["lm_head"]))

    def check_before_sharding(module, *_):
        assert module.get_output_embeddings().weight.is_meta
        assert (module.get_output_embeddings().weight is module.get_input_embeddings().weight) is tied

    def load_on_cpu(module, state_dict, _):
        module.load_state_dict(state_dict, assign=True)

    monkeypatch.setattr(fsdp_strategy.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(fsdp_strategy, "apply_fsdp2", check_before_sharding)
    monkeypatch.setattr(fsdp_strategy, "fsdp2_load_full_state_dict", load_on_cpu)
    strategy = fsdp_strategy.FSDPStrategy(FSDPConfig())
    strategy._fsdp_init_model(model)
    assert (model.get_output_embeddings().weight is model.get_input_embeddings().weight) is tied
