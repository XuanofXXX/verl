"""Enable Megatron's fused local routing conversion on selected Actor instances."""

from functools import partial


def _convert(indices, probs, *, num_experts, fallback):
    from megatron.core.transformer.moe.token_dispatcher import fused_indices_to_multihot

    # The Triton kernel launches one program per row and assumes packed row-major inputs.
    if not indices.numel() or not indices.is_contiguous() or not probs.is_contiguous():
        return fallback(indices, probs)
    return fused_indices_to_multihot(indices, probs, num_experts)


def enable_fused_multihot(chunks):
    """Override only the DeepEP fallback converter, leaving global experimental flags alone."""
    from megatron.core.transformer.moe.token_dispatcher import _DeepepManager

    count = 0
    for chunk in chunks:
        for layer in chunk.modules():
            dispatcher = getattr(layer, "token_dispatcher", None)
            manager = getattr(dispatcher, "_comm_manager", None)
            if not isinstance(manager, _DeepepManager):
                continue
            # Bind the original implementation directly so repeated setup stays idempotent.
            manager._indices_to_multihot = partial(
                _convert,
                num_experts=manager.num_local_experts,
                fallback=_DeepepManager._indices_to_multihot.__get__(manager),
            )
            count += 1
    return count
