"""``trainer.mtp.train_depths`` with ``depth_attention="first_depth_kv"`` on GPU: a small GLM-5 model (Megatron-Bridge's
``GLM5ModelProvider``: absorbed MLA, DSA with top-k index sharing) under TP / CP with the fused DSA kernels ==
the same model at TP=CP=1 with megatron-core's PyTorch sparse attention.

``tests/backends/skyrl_train/mtp/test_first_depth_attention.py`` checks that PyTorch path against vLLM's draft steps on
CPU, with a toy layer and TP=1. This test adds the real layer, sequence parallelism (TP=2), CP=2 and the kernels of the
GLM-5.3 recipes (cuDNN / FlashMLA sparse attention, TileLang indexer): per-depth hidden states and MTP-layer gradients,
on packed sequences.

The kernels take bf16 only, so both sides run them on bf16 inputs, and everything else in fp32. So that rounding
cannot change a discrete choice, both sides select the top-k with the same indexer (the PyTorch one breaks ties
differently), the MTP layer gets the same trunk states in every layout, and each token goes to both experts.

Run (needs 4 GPUs on one node; FlashMLA needs H100 or newer)::
    uv run --isolated --extra dev --extra megatron pytest -s -vvv -m h100 \
      tests/backends/skyrl_train/gpu/gpu_ci/megatron/test_mtp_first_depth_kv.py
"""

import functools
import os
import shutil
import tempfile

import pytest
import torch
import torch.nn.functional as F
from megatron.bridge.models.glm_moe_dsa.glm5_provider import GLM5ModelProvider
from megatron.core import dist_checkpointing
from megatron.core import parallel_state as mpu
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.experimental_attention_variant import dsa, dsa_kernels

from skyrl.backends.skyrl_train.distributed.megatron.megatron_utils import (
    packed_seq_params_for,
)
from skyrl.backends.skyrl_train.distributed.megatron.token_metadata import TokenLayout
from skyrl.backends.skyrl_train.mtp.hidden_capture import (
    maybe_capture_mtp_hidden,
    validate_mtp_layer,
)
from skyrl.backends.skyrl_train.mtp.native_loss_patch import disable_native_mtp_loss
from skyrl.backends.skyrl_train.patches.megatron.patch_dsa_hybrid_indexer import (
    apply_dsa_hybrid_indexer_patch,
)
from tests.backends.skyrl_train.gpu.gpu_ci.megatron.test_mtp_draft_loss_tp_pp_cp import (
    _init_layout,
)
from tests.backends.skyrl_train.gpu.gpu_ci.megatron.test_mtp_hard_label_loss_vs_native import (
    _param_group,
    run_on_one_node,
    teardown_megatron,
)

pytestmark = pytest.mark.h100

DEPTHS = 3
HIDDEN, VOCAB, TOPK = 128, 512, 8
SEQ_LENGTHS = (61, 40, 22)  # longer than TOPK, so the top-k selects
LAYOUTS = ((1, 1), (2, 1), (1, 2), (2, 2))  # (TP, CP)
# Relative L2 difference, from bf16 rounding in the sparse attention (measured: 5e-4 hidden states, 4e-3 gradients).
TOLERANCE = 1e-2


def _build_model(topk_freq: int = 2):
    """The model at the current layout, built as the policy worker does (``provide_distributed_model``)."""
    tp = mpu.get_tensor_model_parallel_world_size()
    provider = GLM5ModelProvider(
        hybrid_layer_pattern="D-DE",  # two decoder layers: DSA + dense MLP, DSA + MoE
        mtp_num_layers=1,
        hidden_size=HIDDEN,
        ffn_hidden_size=256,
        num_attention_heads=4,
        vocab_size=VOCAB,
        seq_length=256,
        init_method_std=0.05,
        activation_func=F.silu,
        gated_linear_unit=True,
        qk_layernorm=True,
        multi_latent_attention=True,
        q_lora_rank=64,
        kv_lora_rank=512,  # the value width FlashMLA requires
        qk_head_dim=96,
        qk_pos_emb_head_dim=64,
        v_head_dim=32,
        mscale=1.0,
        mscale_all_dim=1.0,
        rotary_scaling_factor=1.0,
        apply_rope_fusion=False,
        experimental_attention_variant="dsa",
        dsa_indexer_n_heads=32,
        dsa_indexer_head_dim=128,
        dsa_indexer_topk=TOPK,
        dsa_indexer_topk_freq=topk_freq,
        dsa_indexer_skip_topk_offset=1,
        dsa_indexer_rotate_activation=False,
        dsa_indexer_loss_coeff=0.0,
        dsa_kernel_backend="cudnn",
        attention_backend=AttnBackend.flash,
        cp_comm_type="allgather",
        num_moe_experts=2,
        moe_router_topk=2,
        moe_ffn_hidden_size=64,
        moe_grouped_gemm=True,
        moe_token_dispatcher_type="alltoall",
        moe_router_score_function="sigmoid",
        moe_router_load_balancing_type="none",
        params_dtype=torch.float32,
        bf16=False,
        gradient_accumulation_fusion=False,
        variable_seq_lengths=True,
        tensor_model_parallel_size=tp,
        context_parallel_size=mpu.get_context_parallel_world_size(),
        sequence_parallel=tp > 1,
    )
    provider.finalize()
    (model,) = provider.provide_distributed_model(wrap_with_ddp=False, bf16=False, fp16=False)
    return model.train()


class _Kernels:
    """Runs the DSA kernels on bf16 inputs, as in production, and records each sparse attention's implementation and
    top-k indices. With ``fused_attention`` off the fused sparse attention declines, so megatron-core falls back to its
    PyTorch one."""

    def __init__(self):
        os.environ["SKYRL_DSA_INDEXER_BACKEND"] = "tilelang"  # this process only; as the GLM-5.3 recipes set it
        apply_dsa_hybrid_indexer_patch()
        self.fused_attention, self.calls = True, []
        fused, pytorch = dsa_kernels.run_fused_absorbed_sparse_attention, dsa._unfused_absorbed_dsa_fn
        topk = dsa_kernels.run_fused_qk_topk

        def run_fused(config, query, key, topk_indices, *args, **kwargs):
            if not self.fused_attention:
                return None
            self.calls.append(("fused", topk_indices))
            return fused(config, query.bfloat16(), key.bfloat16(), topk_indices, *args, **kwargs).float()

        def run_pytorch(query, key, topk_indices, *args, **kwargs):
            self.calls.append(("pytorch", topk_indices))
            return pytorch(query.bfloat16(), key.bfloat16(), topk_indices, *args, **kwargs).float()

        def run_topk(config, q, k, weights, *args, **kwargs):
            return topk(config, q.bfloat16(), k.bfloat16(), weights.bfloat16(), *args, **kwargs)

        dsa_kernels.run_fused_absorbed_sparse_attention = run_fused
        dsa._unfused_absorbed_dsa_fn = run_pytorch
        dsa_kernels.run_fused_qk_topk = run_topk


def _batch(device):
    gen = torch.Generator().manual_seed(0)
    shape = (len(SEQ_LENGTHS), max(SEQ_LENGTHS))
    lengths = torch.tensor(SEQ_LENGTHS)[:, None]
    mask = torch.arange(shape[1])[None] < lengths
    ids = torch.randint(1, VOCAB, shape, generator=gen) * mask
    positions = torch.arange(shape[1]).expand(shape) * mask
    return ids.to(device), positions.to(device), mask.to(device)


def _run(model, depth_attention: str, kernels: _Kernels):
    """The depths' hidden states ``[DEPTHS, tokens, HIDDEN]`` (this rank's tokens, zero elsewhere, summed over the
    ranks), the MTP gradients of a random probe of them (summed over the ranks that share a parameter), and the tokens
    depth 1's top-k selects for each of this rank's tokens."""
    tp, cp = mpu.get_tensor_model_parallel_world_size(), mpu.get_context_parallel_world_size()
    ids, positions, mask = _batch("cuda")
    tokens = TokenLayout.build(mask, packed=True, tp_size=tp, cp_size=cp, cp_rank=mpu.get_context_parallel_rank())
    ordinals = tokens.ordinals[0].chunk(tp)[mpu.get_tensor_model_parallel_rank()]  # sequence-parallel rows
    real = ordinals >= 0
    gen = torch.Generator().manual_seed(1)
    trunk = torch.randn(sum(SEQ_LENGTHS), HIDDEN, generator=gen).cuda()
    probe = torch.randn(DEPTHS, sum(SEQ_LENGTHS), HIDDEN, generator=gen).cuda()
    model.zero_grad(set_to_none=True)
    with maybe_capture_mtp_hidden(model, True, DEPTHS, depth_attention=depth_attention) as capture:
        model(tokens.place(ids, 0), tokens.place(positions, 0), None, packed_seq_params=packed_seq_params_for(tokens))
        # The same trunk states in every layout: the trunk's own rounding differences would change a few top-k picks.
        rows = torch.where(real[:, None], trunk[ordinals.clamp(min=0)], 0.0)[:, None]
        assert capture._kwargs["hidden_states"].shape == rows.shape
        capture._kwargs["hidden_states"] = rows
        kernels.calls.clear()
        depths = capture.compute_student_hidden_states()
    assert len(depths) == DEPTHS
    topk = kernels.calls[0][1][0]  # [rows, top-k]: this rank's rows, or its TP group's
    topk_rows = ordinals if topk.shape[0] == ordinals.numel() else tokens.ordinals[0]
    keys = tokens.full().ordinals[0]
    selected = {
        int(row): {int(keys[i]) for i in picks if i >= 0} for row, picks in zip(topk_rows, topk.tolist()) if row >= 0
    }
    hidden = torch.zeros_like(probe)
    for j, out in enumerate(depths):
        hidden[j, ordinals[real]] = out[real, 0].detach()
    sum((out[real, 0] * probe[j, ordinals[real]]).sum() for j, out in enumerate(depths)).backward()

    tp_group, cp_group = mpu.get_tensor_model_parallel_group(), mpu.get_context_parallel_group()
    for group in (tp_group, cp_group):
        torch.distributed.all_reduce(hidden, group=group)
    grads = {}
    for name, param in model.named_parameters():
        if _param_group(name) != "mtp":
            assert param.grad is None, name
            continue
        if param.grad is None:  # the indexer: its top-k passes no gradient
            assert ".indexer." in name, name
            continue
        grad = param.grad.clone()
        # Under sequence parallelism each TP rank sees its own rows: parameters they share need the sum. Experts are
        # shared by all TP ranks here (one expert-parallel rank).
        if getattr(param, "sequence_parallel", False) or not getattr(param, "allreduce", True):
            torch.distributed.all_reduce(grad, group=tp_group)
        torch.distributed.all_reduce(grad, group=cp_group)
        grads[name] = grad
    return hidden, grads, selected


def _rel_diff(actual, expected) -> float:
    return float((actual - expected).norm() / expected.norm().clamp(min=1e-30))


def _load(model, path):
    model.load_state_dict(dist_checkpointing.load(model.sharded_state_dict(), path))


def _layout_vs_reference(world_size: int, rank: int, init_method: str, *, layout) -> dict:
    """Collective over ``layout``'s ranks: the fused kernels there against the PyTorch path at TP=CP=1."""
    torch.cuda.set_device(0)
    torch.distributed.init_process_group("nccl", init_method=init_method, world_size=world_size, rank=rank)
    kernels = _Kernels()
    disable_native_mtp_loss()  # as in production; the forwards then return the trunk's logits only
    ckpt_dir = [tempfile.mkdtemp() if rank == 0 else None]  # the ranks share one node
    torch.distributed.broadcast_object_list(ckpt_dir)
    weights, grads_dir = (os.path.join(ckpt_dir[0], name) for name in ("weights", "grads"))
    if rank == 0:
        os.makedirs(weights)
        os.makedirs(grads_dir)
    torch.distributed.barrier()

    _init_layout(1, 1, 1, 1)
    model = _build_model()
    kernels.fused_attention = False
    dist_checkpointing.save(model.sharded_state_dict(), weights)
    _load(model, weights)  # the saved replica's weights on every rank
    unrolled, _, _ = _run(model, "unrolled", kernels)
    ref, ref_grads, ref_topk = _run(model, "first_depth_kv", kernels)
    assert {name for name, _ in kernels.calls} == {"pytorch"}
    kernels.fused_attention = True
    # Save the gradient in the weights' place: loaded at another layout, it is each rank's shard.
    with torch.no_grad():
        for name, param in model.named_parameters():
            param.copy_(ref_grads[name]) if name in ref_grads else param.zero_()
    dist_checkpointing.save(model.sharded_state_dict(), grads_dir)
    del model

    _init_layout(layout[0], 1, layout[1], 1)
    model = _build_model()
    validate_mtp_layer(model, DEPTHS, "first_depth_kv")
    _load(model, grads_dir)
    ref_shards = {n: p.detach().clone() for n, p in model.named_parameters() if n in ref_grads}
    _load(model, weights)
    ours, grads, topk = _run(model, "first_depth_kv", kernels)
    assert grads.keys() == ref_shards.keys(), grads.keys() ^ ref_shards.keys()
    out = dict(
        hidden=[_rel_diff(a, b) for a, b in zip(ours, ref)],
        unrolled=[_rel_diff(a, b) for a, b in zip(unrolled, ref)],
        grads={name: _rel_diff(grads[name], ref_shards[name]) for name in grads},
        kernels=[name for name, _ in kernels.calls],
        topk_mismatches=sum(topk[row] != ref_topk[row] for row in topk),
    )
    # Without index sharing the fused kernel keeps its top-k to itself: rejected when the model is built.
    model = _build_model(topk_freq=1)
    try:
        validate_mtp_layer(model, DEPTHS, "first_depth_kv")
        out["rejects_unshared_topk"] = False
    except ValueError as e:
        out["rejects_unshared_topk"] = "dsa_indexer_topk_freq" in str(e)
    torch.distributed.barrier()
    if rank == 0:
        shutil.rmtree(ckpt_dir[0], ignore_errors=True)
    teardown_megatron()
    return out


@pytest.mark.parametrize("layout", LAYOUTS, ids=lambda layout: "tp{}-cp{}".format(*layout))
def test_first_depth_kv_with_fused_kernels_matches_reference(layout, module_scoped_ray_init_fixture):
    results = run_on_one_node(functools.partial(_layout_vs_reference, layout=layout), layout[0] * layout[1])
    for rank, r in enumerate(results):
        worst = max(r["grads"], key=r["grads"].get)
        print(f"\n===== TP={layout[0]} CP={layout[1]} rank {rank}: hidden {r['hidden']}, unrolled {r['unrolled']}")
        print(f"worst gradient {worst}: {r['grads'][worst]}, top-k mismatches {r['topk_mismatches']}")
    for r in results:
        # Depth 1, then each deeper depth in the forward and in its recompute.
        assert r["kernels"] == ["fused"] * (1 + 2 * (DEPTHS - 1)), r["kernels"]
        assert r["topk_mismatches"] == 0
        assert max(r["hidden"]) < TOLERANCE, r["hidden"]
        assert max(r["grads"].values()) < TOLERANCE, r["grads"]
        # The test tells the two modes apart: past depth 1 they differ by far more than the tolerance.
        assert min(r["unrolled"][1:]) > 10 * TOLERANCE, r["unrolled"]
        assert r["rejects_unshared_topk"]
