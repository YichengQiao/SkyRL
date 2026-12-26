"""``patch_dsa_cudnn_causal_offsets.py``: megatron-core's cuDNN DSA indexer top-k under packed context parallelism (CP).

One process plays each CP rank in turn and calls the indexer as ``DSAttention`` does, so one GPU is enough. Every
row's picks must match a brute-force fp32 top-k over the keys it may see. Without the patch, 57-75% of rows differ.

cuDNN's DSA kernels need H100 or newer, so this runs in the opt-in H100 suite.

Run with:
uv run --isolated --extra dev --extra megatron pytest -s -m h100 \
    tests/backends/skyrl_train/gpu/gpu_ci/patches/megatron/test_dsa_cudnn_causal_offsets.py
"""

import pytest
import torch

pytestmark = [pytest.mark.megatron, pytest.mark.h100]

HEADS, HEAD_DIM = 32, 128


def _mean_and_min_recall(lengths, cp_size, topk, return_topk_scores):
    """Recall per row vs brute force, over all rows of all CP ranks."""
    from megatron.core.transformer.experimental_attention_variant import (
        dsa_cudnn_kernels,
        dsa_layout,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(0)
    cu = torch.tensor([0, *lengths], device=device).cumsum(0).int()
    total = sum(lengths)
    local = total // cp_size
    sequence_ids = torch.repeat_interleave(torch.arange(len(lengths), device=device), cu.diff())

    def rand(*shape):
        return torch.randn(*shape, device=device, generator=gen).bfloat16()

    # BSHD (batch 1), as `_indexer_topk_bshd` takes them.
    q, k, w = rand(1, total, HEADS, HEAD_DIM), rand(1, total, HEAD_DIM), rand(1, total, HEADS)
    single = len(lengths) == 1
    packed = {}
    if not single:
        packed = dict(
            packed_cu_seqlens_q=cu,
            packed_cu_seqlens_k=cu,
            packed_max_seqlen_q=max(lengths),
            packed_max_seqlen_k=max(lengths),
        )
    recalls = []
    for rank in range(cp_size):
        rows = dsa_layout.build_packed_allgather_cp_local_positions(cu, cp_size, rank, device, output_size=local)
        starts, ends = cu[sequence_ids[rows]].int(), (rows + 1).int()
        picks, _, _ = dsa_cudnn_kernels._indexer_topk_bshd(
            q[:, rows].contiguous(),
            k,
            w[:, rows].contiguous(),
            topk,
            varlen_starts=starts,
            varlen_ends=ends,
            return_scores=False,
            return_topk_scores=return_topk_scores,  # True is the indexer-loss path
            use_local_indexer_varlen=True,
            single_packed_thd_sequence=single,
            local_packed_cp_rank=rank,
            local_packed_cp_query_len=local,
            packed_cp_size=cp_size,
            **packed,
        )
        scores = torch.zeros(local, total, device=device)
        for head in range(HEADS):
            scores += (q[0, rows, head].float() @ k[0].float().T).relu_() * w[0, rows, head].float()[:, None]
        keys = torch.arange(total, device=device)
        visible = (keys >= starts[:, None]) & (keys < ends[:, None])
        budget = visible.sum(-1).clamp(max=topk)
        order = scores.masked_fill(~visible, float("-inf")).topk(min(topk, total), dim=-1).indices
        want = torch.zeros_like(visible).scatter_(1, order, True) & visible

        picks = picks[0].long()
        assert ((picks >= 0).sum(-1) == budget).all()
        got = torch.zeros(local, total + 1, dtype=torch.bool, device=device)
        got.scatter_(1, picks.masked_fill(picks < 0, total), True)
        assert not (got[:, :total] & ~visible).any(), "picked a key outside the row's causal prefix"
        recalls.append((got[:, :total] & want).sum(-1) / budget)
    recalls = torch.cat(recalls)
    return recalls.mean().item(), recalls.min().item()


@pytest.mark.parametrize("return_topk_scores", [False, True], ids=["topk", "loss"])
@pytest.mark.parametrize(
    "lengths, cp_size, topk",
    [
        ([64, 40, 24], 2, 8),
        ([512, 256], 2, 64),
        ([4096, 4096], 2, 512),
        ([4096, 2048, 1024], 4, 512),
        ([4096], 2, 512),
        ([4096], 4, 512),
    ],
    ids=lambda v: "-".join(map(str, v)) if isinstance(v, list) else str(v),
)
def test_packed_cp_topk_matches_brute_force(lengths, cp_size, topk, return_topk_scores):
    from skyrl.backends.skyrl_train.patches.megatron.patch_dsa_cudnn_causal_offsets import (
        apply_dsa_cudnn_causal_offsets_patch,
    )

    apply_dsa_cudnn_causal_offsets_patch()
    mean, worst = _mean_and_min_recall(lengths, cp_size, topk, return_topk_scores)
    print(f"{lengths} cp={cp_size} topk={topk}: recall mean {mean:.6f} min {worst:.4f}")
    # Near-ties at the K-th score may resolve differently in the kernel's precision.
    assert mean > 0.999
    assert worst >= 1 - max(1, 0.02 * topk) / topk
