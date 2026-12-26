"""Pass the causal offsets that megatron-core's cuDNN DSA indexer leaves out under context parallelism (CP).

``dsa_cudnn_kernels`` scores a CP rank's front and back query segments against longer key prefixes and
expects cuDNN to align the causal mask bottom-right: query row ``i`` sees ``seqlen_k * ratio - seqlen_q + i + 1``
tokens. cuDNN frontend >= 1.26 (NVIDIA/cudnn-frontend#316) aligns the mask top-left (``i + 1`` tokens) unless the
caller passes ``q_causal_offsets``, so most rows silently miss their nearest keys and get a wrong top-k.

This wraps the one cuDNN entry point, ``indexer_forward_wrapper``, and fills in the offsets. It covers one or more
packed sequences, with and without the indexer loss. Calls with equal query and key lengths are unchanged.
"""

import inspect

from loguru import logger

_APPLIED = False


def _with_causal_offsets(indexer_forward):
    """``indexer_forward_wrapper`` with bottom-right alignment when the caller passes no ``q_causal_offsets``."""
    import torch

    def indexer_forward_wrapper(q, k, w, *, ratio, cu_seqlens_q=None, cu_seqlens_k=None, **kwargs):
        if kwargs.get("q_causal_offsets") is None:
            if cu_seqlens_q is not None:
                offsets = cu_seqlens_k.diff() * ratio - cu_seqlens_q.diff()
                kwargs["q_causal_offsets"] = offsets.to(torch.int32).contiguous()
            elif k.size(1) * ratio != q.size(1):
                offset = k.size(1) * ratio - q.size(1)
                kwargs["q_causal_offsets"] = torch.full((q.size(0),), offset, dtype=torch.int32, device=q.device)
        return indexer_forward(q, k, w, ratio=ratio, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k, **kwargs)

    return indexer_forward_wrapper


class _CausalOffsetDSA:
    """The cuDNN ``DSA`` namespace with only ``indexer_forward_wrapper`` replaced."""

    def __init__(self, dsa):
        self._dsa = dsa
        self.indexer_forward_wrapper = _with_causal_offsets(dsa.indexer_forward_wrapper)

    def __getattr__(self, name):
        return getattr(self._dsa, name)


def apply_dsa_cudnn_causal_offsets_patch() -> None:
    global _APPLIED
    if _APPLIED:
        return
    from megatron.core.transformer.experimental_attention_variant import (
        dsa_cudnn_kernels,
    )

    _APPLIED = True
    if "q_causal_offsets" in inspect.getsource(dsa_cudnn_kernels):
        logger.warning("megatron-core passes q_causal_offsets itself; patch_dsa_cudnn_causal_offsets.py can go")
        return
    original = dsa_cudnn_kernels._ensure_dsa_namespace

    def _ensure_dsa_namespace():
        # megatron-core imports cuDNN on the first DSA call, so wrap the namespace after that.
        original()
        if not isinstance(dsa_cudnn_kernels._cudnn_dsa, _CausalOffsetDSA):
            dsa_cudnn_kernels._cudnn_dsa = _CausalOffsetDSA(dsa_cudnn_kernels._cudnn_dsa)

    dsa_cudnn_kernels._ensure_dsa_namespace = _ensure_dsa_namespace
