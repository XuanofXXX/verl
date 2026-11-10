# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Router Replay Utilities
Utilities for handling router replay functionality in Megatron models.
"""

import inspect
import math
import warnings

import torch

try:
    from megatron.core.pipeline_parallel.utils import is_vp_first_stage, is_vp_last_stage
except ImportError:
    warnings.warn("NPU not support router replay for now.", stacklevel=2)
    pass

from megatron.core import parallel_state as mpu
from megatron.core.pipeline_parallel.schedules import get_schedule_table
from megatron.core.tensor_parallel import gather_from_sequence_parallel_region, scatter_to_sequence_parallel_region
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import get_transformer_layer_offset

from verl.models.mcore.util import (
    postprocess_packed_seqs,
    postprocess_thd_engine,
    preprocess_packed_seqs,
    preprocess_thd_engine,
)
from verl.utils.device import get_device_name
from verl.utils.megatron.router_metrics import format_router_metrics
from verl.utils.megatron.router_replay_patch import RouterReplay, RouterReplayAction

device_name = get_device_name()


def _context_parallel_layout(tf_config) -> str:
    if getattr(tf_config, "experimental_attention_variant", None) == "dsv4_hybrid":
        return "contiguous"
    return "zigzag"


# from megatron.core.transformer.transformer_block import get_num_layers_to_build
def get_num_layers_to_build(config: TransformerConfig, vp_stage: int | None = None, pp_rank: int | None = None) -> int:
    """
    Determine the number of transformer layers to build for the current pipeline stage.
    Args:
        config (TransformerConfig): Configuration object containing transformer model parameters.
        vp_stage (Optional[int]): Virtual pipeline stage number.
        pp_rank (Optional[int]): Pipeline parallel rank.

    Returns:
        int: The number of layers to be built for the current pipeline stage.
    """
    # If we have a custom PP layout, straightforwardly
    # return the number of decoders in the layout array.
    if hasattr(config, "pipeline_model_parallel_layout") and config.pipeline_model_parallel_layout is not None:
        from megatron.core.transformer.enums import LayerType

        return config.pipeline_model_parallel_layout.get_num_layers_to_build(
            layer_type=LayerType.decoder, vp_stage=vp_stage
        )

    # Fallback for legacy tests.
    if pp_rank is None:
        pp_rank = mpu.get_pipeline_model_parallel_rank()

    is_first_pp_stage = pp_rank == 0
    is_last_pp_stage = pp_rank == config.pipeline_model_parallel_size - 1

    if config.num_layers_in_first_pipeline_stage is not None or config.num_layers_in_last_pipeline_stage is not None:
        assert not (config.account_for_embedding_in_pipeline_split or config.account_for_loss_in_pipeline_split), (
            " \
        Does not support standalone embedding stage and standalone loss stage with uneven pp"
        )
        # Number of layers to distribute over rest of pipeline stages
        layers_to_distribute = config.num_layers
        # Number of pipeline stages left for distributing transformer layers
        pipeline_stages_left = config.pipeline_model_parallel_size

        # If the uneven first (last) pipeline stage is enabled, remove the specified number
        # of layers to calculate the number of layers on each middle pipeline stage.
        if config.num_layers_in_first_pipeline_stage is not None:
            layers_to_distribute -= config.num_layers_in_first_pipeline_stage
            pipeline_stages_left -= 1

        if config.num_layers_in_last_pipeline_stage is not None:
            layers_to_distribute -= config.num_layers_in_last_pipeline_stage
            pipeline_stages_left -= 1

        # If pp_size <= 2, we do not have any intermediate pipeline stages, and we do not
        # need to check if the left over layers are divisible by the left over stages.
        if pipeline_stages_left > 0:
            assert layers_to_distribute % pipeline_stages_left == 0, (
                "With uneven pipelineing the left over layers must be divisible by left over stages"
            )
            num_layers_per_pipeline_rank = layers_to_distribute // pipeline_stages_left
        else:
            num_layers_per_pipeline_rank = 0

        # If the uneven first (last) pipeline stage is enabled, return the specified number
        # of layers for all virtual pipeline parallel stages within the first (last) pipeline
        # parallel stage.

        if is_first_pp_stage and config.num_layers_in_first_pipeline_stage is not None:
            num_layers_per_pipeline_rank = config.num_layers_in_first_pipeline_stage

        if is_last_pp_stage and config.num_layers_in_last_pipeline_stage is not None:
            num_layers_per_pipeline_rank = config.num_layers_in_last_pipeline_stage
    else:
        # Include the embedding layer and loss layer into pipeline parallelism partition
        num_layers = config.num_layers
        if config.account_for_embedding_in_pipeline_split:
            num_layers += 1

        if config.account_for_loss_in_pipeline_split:
            num_layers += 1

        assert num_layers % config.pipeline_model_parallel_size == 0, (
            "num_layers should be divisible by pipeline_model_parallel_size"
        )
        num_layers_per_pipeline_rank = num_layers // config.pipeline_model_parallel_size

    vp_size = config.virtual_pipeline_model_parallel_size
    if vp_size is not None and config.pipeline_model_parallel_size > 1:
        # Interleaved pipeline parallelism:
        # Number of layers in each model chunk is the number of layers in the stage,
        # divided by the number of model chunks in a stage.
        # With 8 layers, 2 stages, and 4 model chunks, we want an assignment of
        # layers to stages like (each list is a model chunk):
        # Stage 0: [0]  [2]  [4]  [6]
        # Stage 1: [1]  [3]  [5]  [7]
        # With 8 layers, 2 stages, and 2 virtual stages, we want an assignment of
        # layers to stages like (each list is a model chunk):
        # Stage 0: [0, 1]  [4, 5]
        # Stage 1: [2, 3]  [6, 7]

        assert num_layers_per_pipeline_rank % vp_size == 0, (
            f"num_layers_per_pipeline_rank {num_layers_per_pipeline_rank} \
            should be divisible by vp_size {vp_size}"
        )
        num_layers_per_virtual_stage = num_layers_per_pipeline_rank // vp_size

        num_layers_to_build = num_layers_per_virtual_stage

    else:
        # Non-interleaved pipeline parallelism:
        # Each stage gets a contiguous set of layers.
        num_layers_to_build = num_layers_per_pipeline_rank

    # The embedding (or loss) layer cannot function as a standalone transformer layer
    # Reduce the number of layers to construct by 1 on the first (or last) stage if the
    # embedding (or loss) layer is included in the pipeline parallelism partition and placement.
    if config.account_for_embedding_in_pipeline_split:
        if is_vp_first_stage(vp_stage, vp_size) and is_first_pp_stage:
            num_layers_to_build -= 1
            assert num_layers_to_build >= 0, "Not enough layers in the first virtual pipeline stage"

    if config.account_for_loss_in_pipeline_split:
        if is_vp_last_stage(vp_stage, vp_size) and is_last_pp_stage:
            num_layers_to_build -= 1
            assert num_layers_to_build >= 0, "Not enough layers in the last virtual pipeline stage"

    return num_layers_to_build


def is_moe_layer(tf_config, layer_idx):
    moe_layer_freq = getattr(tf_config, "moe_layer_freq", None)

    if isinstance(moe_layer_freq, int):
        return layer_idx % moe_layer_freq == 0
    elif isinstance(moe_layer_freq, list):
        return moe_layer_freq[layer_idx] == 1
    else:
        raise ValueError(f"Unsupported moe_layer_freq type: {type(moe_layer_freq)}")


def get_moe_num_layers_to_build(
    config: TransformerConfig, vp_stage: int | None = None, pp_rank: int | None = None
) -> int:
    """Count the number of MoE layers assigned to the current rank.
    When ``moe_layer_freq`` is 1 or unset, every transformer layer is an MoE
    layer, so the count equals the total layer count. Otherwise only layers
    whose global index satisfies the frequency predicate are counted.
    Args:
        config: Megatron TransformerConfig providing layer layout information.
        vp_stage: Virtual-pipeline stage index (None defaults to current).
        pp_rank: Pipeline-parallel rank (None defaults to current).
    Returns:
        Number of MoE layers on the specified rank/stage.
    """
    total_layers = get_num_layers_to_build(config, vp_stage=vp_stage, pp_rank=pp_rank)

    sig = inspect.signature(get_transformer_layer_offset)
    # core 0.12.1 is not support vp_stage and pp_rank as parameters
    if "vp_stage" in sig.parameters and "pp_rank" in sig.parameters:
        layer_offset = get_transformer_layer_offset(config, vp_stage=vp_stage, pp_rank=pp_rank)
    elif "pp_rank" in sig.parameters:
        layer_offset = get_transformer_layer_offset(config, pp_rank=pp_rank)
    else:
        layer_offset = get_transformer_layer_offset(config)

    local_global_indices = range(layer_offset, layer_offset + total_layers)

    num_moe_layers = sum(1 for idx in local_global_indices if is_moe_layer(config, idx))

    return num_moe_layers


def _context_parallel_layout(tf_config) -> str:
    """Return the CP row layout used for THD packing, matching MegatronEngine.

    Router-replay tensors must be sharded exactly like the model's own token rows; otherwise the
    replayed routes are attached to the wrong tokens (or the shapes disagree outright, since the
    zigzag layout doubles the alignment). Keep this in sync with
    ``MegatronEngine._get_context_parallel_layout``.
    """
    if getattr(tf_config, "experimental_attention_variant", None) == "dsv4_hybrid":
        return "contiguous"
    return "zigzag"


def merge_router_topk_indices(
    attention_mask,
    input_ids,
    mini_layer_topk_idx_list,
    tf_config,
    vp_rank=None,
    local_cp_size=None,
    model=None,
):
    """
    Merge recorded router top-k indices across sequence-parallel ranks for all router instances,
    then pack/unpack them to align with the original (batch, seq_len) layout and append the result.

    Args:
        attention_mask (torch.Tensor): Attention mask of shape [batch_size, seq_len]. Used to determine
            the valid token positions during pack/unpack.
        input_ids (torch.Tensor): Input token IDs of shape [batch_size, seq_len]. Used together with
            attention_mask for sequence packing/unpacking.
        mini_layer_topk_idx_list (list): A Python list to which the merged top-k indices tensor will be appended.
        tf_config: Megatron/Transformer engine configuration object. Used to locate router instances for
            the current micro-batch.
        vp_rank (Optional[int]): Virtual pipeline stage rank override. If None, the current VP rank from
            Megatron parallel state will be used.
        model: The forwarded model chunk. When given, routes are collected from its own routers instead
            of inferring their location in the process-global router registry.

    Returns:
        None: The function has side effects only; it appends a tensor of shape
        [1, dynamic_bs_all, layer_num, topk] to mini_layer_topk_idx_list.
    """
    with torch.no_grad():
        if not input_ids.is_nested and attention_mask is None:
            raise RuntimeError("router replay RECORD requires attention_mask for non-nested BSHD inputs.")
        vp_rank = 0 if vp_rank is None else vp_rank
        if model is not None:
            model_routers = sorted(iter_model_routers(model), key=lambda item: item[0])
            layer_numbers = [layer_number for layer_number, _ in model_routers]
            if len(layer_numbers) != len(set(layer_numbers)):
                raise RuntimeError(
                    "router replay RECORD found duplicate layer numbers in the forwarded model: "
                    f"layer_numbers={layer_numbers}, vp_rank={vp_rank}"
                )
            router_instances_list = [router for _, router in model_routers]
        else:
            router_instances_list = RouterReplayHelper.get_micro_batch_router_list(tf_config, vp_rank)

        if not router_instances_list:
            expected = get_moe_num_layers_to_build(tf_config, vp_rank)
            if expected:
                raise RuntimeError(
                    "router replay RECORD found no routers in a stage that expects MoE layers: "
                    f"expected={expected}, vp_rank={vp_rank}"
                )
            topk = getattr(tf_config, "moe_router_topk", None)
            if not isinstance(topk, int) or topk <= 0:
                raise RuntimeError(
                    "router replay RECORD cannot build an empty local route map without a positive "
                    f"moe_router_topk, got {topk!r}."
                )
            if input_ids.is_nested:
                empty_routes = [
                    torch.empty((tokens.shape[0], 0, topk), dtype=torch.int16) for tokens in input_ids.unbind()
                ]
                mini_layer_topk_idx_list.append(torch.nested.as_nested_tensor(empty_routes, layout=torch.jagged))
            else:
                batch_size, seq_len = attention_mask.shape[:2]
                mini_layer_topk_idx_list.append(
                    torch.empty((batch_size, seq_len, 0, topk), dtype=torch.int16, device="cpu")
                )
            return

        recorded_local_positions = [
            idx for idx, router in enumerate(router_instances_list) if router.recorded_topk_idx is not None
        ]
        missing = [idx for idx, router in enumerate(router_instances_list) if router.recorded_topk_idx is None]
        if missing:
            local_rank_info = get_current_rank_layer_info(tf_config, vp_rank)
            raise RuntimeError(
                "router replay RECORD did not capture all local routers: "
                f"missing_local_positions={missing}, selected={len(router_instances_list)}, "
                f"registry={len(RouterReplay.router_instances)}, "
                f"recorded_local_positions={recorded_local_positions}, local_layer_range={local_rank_info}, "
                f"pp_rank={mpu.get_pipeline_model_parallel_rank()}, vp_rank={vp_rank}"
            )

        layers_topk_idx = []
        for router in router_instances_list:
            layers_topk_idx.append(router.recorded_topk_idx.to(torch.int16))  # dynamic_bs, topk

        # layer_num, dynamic_bs, topk  -> dynamic_bs, layer_num, topk
        layers_topk_idx = torch.stack(layers_topk_idx).permute(1, 0, 2).to(device_name)
        layers_topk_idx = layers_topk_idx.contiguous().view(torch.uint8)
        # dynamic_bs, layer_num, topk -> 1, dynamic_bs_all, layer_num, topk
        layers_topk_idx = (
            gather_from_sequence_parallel_region(layers_topk_idx, tensor_parallel_output_grad=False)
            .unsqueeze(0)
            .contiguous()
        )

        fp8 = tf_config.fp8
        use_fp8_padding = fp8 in ["e4m3", "hybrid"]
        cp_layout = _context_parallel_layout(tf_config)
        min_local_rows = (
            tf_config.csa_window_size
            if getattr(tf_config, "experimental_attention_variant", None) == "dsv4_hybrid"
            else None
        )

        if input_ids.is_nested:
            batch_size = input_ids.shape[0]
            _, packed_seq_params, _ = preprocess_thd_engine(
                input_ids,
                pre_process=True,
                use_fp8_padding=use_fp8_padding,
                min_local_rows=min_local_rows,
                local_cp_size=local_cp_size,
                cp_layout=cp_layout,
            )
            layers_topk_idx = postprocess_thd_engine(
                layers_topk_idx,
                packed_seq_params,
                input_ids,
                batch_size,
                post_process=True,
                local_cp_size=local_cp_size,
                cp_layout=cp_layout,
            )
            # Undo the uint8 view. Nested tensors have no view(dtype), so reinterpret
            # the packed values buffer and re-wrap it on the same offsets.
            layers_topk_idx = torch.nested.nested_tensor_from_jagged(
                layers_topk_idx.values().contiguous().view(torch.int16), offsets=layers_topk_idx.offsets()
            )
        else:
            batch_size, seq_len = attention_mask.shape[:2]
            _, packed_seq_params = preprocess_packed_seqs(
                input_ids, attention_mask, pre_process=True, use_fp8_padding=use_fp8_padding
            )
            layers_topk_idx = postprocess_packed_seqs(
                layers_topk_idx, packed_seq_params, attention_mask, batch_size, seq_len, post_process=True
            )
            layers_topk_idx = layers_topk_idx.view(torch.int16)
        mini_layer_topk_idx_list.append(layers_topk_idx.cpu())


def build_r3_replay_mask(input_ids: torch.Tensor, response_mask: torch.Tensor) -> torch.Tensor:
    """Build a full-sequence replay mask for rollout-captured routes.

    Response logprobs are read from shifted model rows, but those rows attend to
    earlier hidden states whose MoE routing also affects the result. Replay every
    causal row that can influence response logprobs and skip only the final
    response row, whose logits are not used by ``no_padding_2_padding``.
    """
    total_lens = input_ids.offsets().diff()
    response_lens = response_mask.sum(dim=-1).to(device=total_lens.device, dtype=total_lens.dtype)
    bs = total_lens.size(0)
    values = torch.tensor([True, False], dtype=torch.bool, device=total_lens.device).repeat(bs)
    replay_lens = torch.where(response_lens > 0, total_lens - 1, torch.zeros_like(total_lens))
    suffix_lens = total_lens - replay_lens
    counts = torch.stack([replay_lens, suffix_lens], dim=1).flatten()
    mask_values = torch.repeat_interleave(values, counts)
    return torch.nested.nested_tensor_from_jagged(mask_values, offsets=input_ids.offsets())


def align_r3_router_replay_data(
    layers_topk_idx: torch.Tensor, input_ids: torch.Tensor, *, hf_config=None, tf_config=None
) -> torch.Tensor:
    """Align rollout routes with full training inputs one sequence at a time.

    Autoregressive rollout records the routes used to predict each generated
    token, so it has no route for the final generated token. The R3 replay mask
    leaves that final model row native; append one ignored placeholder per
    affected sequence so route and model tensors still have identical shapes.

    Native Ling splits each HF layer into attention and MLP positions. Convert
    its full logical-layer rollout routes to MoE-only order before replay's
    physical-layer indexing. R2 already records MoE-only routes and must not
    pass through this conversion.
    """
    if not layers_topk_idx.is_nested or not input_ids.is_nested:
        raise TypeError("R3 router replay requires jagged route targets and input_ids")

    route_parts = list(layers_topk_idx.unbind())
    logical_moe_layers = None
    if (
        getattr(hf_config, "model_type", None) == "bailing_hybrid"
        and tf_config is not None
        and tf_config.num_layers != hf_config.num_hidden_layers
    ):
        logical_layers = hf_config.num_hidden_layers
        pattern = getattr(tf_config, "hybrid_layer_pattern", None)
        if (
            tf_config.num_layers != 2 * logical_layers
            or not isinstance(pattern, str)
            or len(pattern) != tf_config.num_layers
            or any(pattern[i] not in "K+" or pattern[i + 1] not in "-E" for i in range(0, len(pattern), 2))
            or any(is_moe_layer(tf_config, i) != (symbol == "E") for i, symbol in enumerate(pattern))
        ):
            raise ValueError("Unsupported Ling HybridModel layer layout for R3 router replay")
        logical_moe_layers = [i for i in range(logical_layers) if pattern[2 * i + 1] == "E"]
        for routes in route_parts:
            if routes.shape[1] != logical_layers:
                raise ValueError(f"Ling R3 expects {logical_layers} logical rollout layers, got {routes.shape[1]}")
    input_lens = [int(length) for length in input_ids.offsets().diff().tolist()]
    if len(route_parts) != len(input_lens):
        raise RuntimeError(
            f"R3 router replay has {len(route_parts)} route sequences for {len(input_lens)} input sequences"
        )

    aligned_parts = []
    for sample_id, (routes, input_len) in enumerate(zip(route_parts, input_lens, strict=True)):
        if logical_moe_layers is not None:
            indices = torch.tensor(logical_moe_layers, dtype=torch.long, device=routes.device)
            routes = routes.index_select(1, indices)
        route_len = routes.shape[0]
        if route_len == input_len:
            aligned_parts.append(routes)
        elif route_len == input_len - 1:
            placeholder = torch.zeros((1, *routes.shape[1:]), dtype=routes.dtype, device=routes.device)
            aligned_parts.append(torch.cat((routes, placeholder), dim=0))
        else:
            raise RuntimeError(
                f"R3 router replay sample {sample_id} has {route_len} route rows for {input_len} input tokens; "
                "expected equal lengths or exactly one missing final route"
            )

    return torch.nested.as_nested_tensor(aligned_parts, layout=torch.jagged)


def merge_router_topk_probs(
    input_ids, mini_layer_topk_prob_list, tf_config, vp_rank=None, local_cp_size=None, model=None, extra_features=0
):
    """Merge old-policy top-k router probabilities into the batch layout.

    The layout transformations intentionally mirror
    :func:`merge_router_topk_indices`, yielding one nested tensor with shape
    ``[batch, tokens, local_moe_layers, topk]`` per scheduled micro-batch.
    """
    with torch.no_grad():
        routers = (
            [router for _, router in sorted(iter_model_routers(model), key=lambda item: item[0])]
            if model is not None
            else RouterReplayHelper.get_micro_batch_router_list(tf_config, vp_rank)
        )
        if not routers:
            if get_moe_num_layers_to_build(tf_config, vp_rank):
                raise RuntimeError("RSPO probability capture found no routers for a stage with MoE layers.")
            empty = [
                torch.empty((tokens.shape[0], 0, tf_config.moe_router_topk + extra_features))
                for tokens in input_ids.unbind()
            ]
            mini_layer_topk_prob_list.append(torch.nested.as_nested_tensor(empty, layout=torch.jagged))
            return
        if any(router.recorded_topk_probs is None for router in routers):
            raise RuntimeError("RSPO old-policy pass did not capture probabilities for every local MoE layer.")
        layers_topk_probs = torch.stack([router.recorded_topk_probs for router in routers]).permute(1, 0, 2)
        restored = restore_router_token_values(layers_topk_probs, input_ids, tf_config, local_cp_size)
        mini_layer_topk_prob_list.append(restored.cpu())


def split_routing_reference(reference, num_moe_layers, topk):
    """Reduce gathered old-pass system regret, without retaining full router logits.

    Input: nested [batch, tokens, L_moe, topk + 1]. Returns selected old
    log-probs [batch, tokens, L_moe, topk] and system delta [batch, tokens].
    """
    if not reference.is_nested or num_moe_layers <= 0 or topk <= 0:
        raise ValueError("Routing reference requires nested tokens and positive layer/top-k counts")
    payload = reference.values()
    expected = (num_moe_layers, topk + 1)
    if tuple(payload.shape[1:]) != expected:
        raise ValueError(f"Routing reference layer/top-k mismatch: {payload.shape[1:]} != {expected}")
    offsets = reference.offsets()
    system = torch.nested.nested_tensor_from_jagged(payload[..., -1].mean(-1).detach(), offsets=offsets)
    selected = torch.nested.nested_tensor_from_jagged(payload[..., :-1].contiguous().detach(), offsets=offsets)
    return selected, system


@torch.no_grad()
def restore_router_token_values(router_values, input_ids, tf_config, local_cp_size=None):
    """Undo SP/CP/padding for router features using the existing reference layout.

    Input [local_router_tokens, ...], output nested [batch, input_tokens, ...].
    Also used for update signals, so loss weights follow exactly the same
    token positions as frozen old-policy references.
    """
    router_values = (
        gather_from_sequence_parallel_region(router_values.to(device_name), tensor_parallel_output_grad=False)
        .unsqueeze(0)
        .contiguous()
    )

    use_fp8_padding = tf_config.fp8 in ["e4m3", "hybrid"]
    if not input_ids.is_nested:
        raise NotImplementedError("RSPO probability capture currently requires packed/nested input_ids.")
    batch_size = input_ids.shape[0]
    _, packed_seq_params, _ = preprocess_thd_engine(
        input_ids,
        pre_process=True,
        use_fp8_padding=use_fp8_padding,
        local_cp_size=local_cp_size,
        cp_layout=_context_parallel_layout(tf_config),
        min_local_rows=(tf_config.csa_window_size if _context_parallel_layout(tf_config) == "contiguous" else None),
    )
    router_values = postprocess_thd_engine(
        router_values,
        packed_seq_params,
        input_ids,
        batch_size,
        post_process=True,
        local_cp_size=local_cp_size,
        cp_layout=_context_parallel_layout(tf_config),
    )
    return router_values


def set_router_replay_data(
    layers_topk_idx,
    attention_mask,
    tf_config,
    vp_rank=None,
    replay_mask=None,
    local_cp_size=None,
    model=None,
    layers_topk_probs=None,
    native_layers_topk_idx=None,
):
    """
    Scatter the packed router top-k indices back to sequence-parallel ranks and update each local
    RouterReplay instance with target indices for replay mode.

    This function prepares the per-layer, per-sample top-k routing decisions (recorded during an earlier
    forward) so that subsequent replay passes can follow exactly the same routing.

    Args:
        layers_topk_idx (torch.Tensor): Router top-k indices with shape [bs, max_seq_len, layer_num, topk].
            This should be the merged output produced by merge_router_topk_indices.
        attention_mask (torch.Tensor): Attention mask [batch_size, seq_len] used for pack/unpack alignment.
        tf_config: Megatron/Transformer engine configuration object.
        vp_rank (Optional[int]): Virtual pipeline stage rank override. If None, the current VP rank from
            Megatron parallel state will be used.
        replay_mask (Optional[torch.Tensor]): Optional per-token mask. Masked tokens use replayed routes;
            unmasked tokens keep native Megatron routes.
        model: The forwarded model (or list of VPP chunks). When given, targets are written to its own
            routers instead of a positional slice of the global RouterReplay.router_instances list.

    Returns:
        None: The function updates internal RouterReplay instances in-place.
    """
    if layers_topk_idx is None:
        raise RuntimeError("router_replay REPLAY requires routed_experts from the preceding RECORD forward.")

    with torch.no_grad():
        vp_rank = 0 if vp_rank is None else vp_rank
        fp8 = tf_config.fp8
        use_fp8_padding = fp8 in ["e4m3", "hybrid"]
        cp_layout = _context_parallel_layout(tf_config)
        min_local_rows = (
            tf_config.csa_window_size
            if getattr(tf_config, "experimental_attention_variant", None) == "dsv4_hybrid"
            else None
        )

        def pack_and_scatter(value):
            if value.is_nested:
                packed, _, _ = preprocess_thd_engine(
                    value,
                    pre_process=True,
                    use_fp8_padding=use_fp8_padding,
                    min_local_rows=min_local_rows,
                    local_cp_size=local_cp_size,
                    cp_layout=cp_layout,
                )
            else:
                if attention_mask is None:
                    raise RuntimeError("router replay REPLAY requires attention_mask for non-nested BSHD inputs.")
                packed, _ = preprocess_packed_seqs(
                    value,
                    attention_mask,
                    pre_process=True,
                    use_fp8_padding=use_fp8_padding,
                )
            return scatter_to_sequence_parallel_region(packed.contiguous().to(device_name).squeeze(0))

        layers_topk_idx_reshape = pack_and_scatter(layers_topk_idx).permute(1, 0, 2)
        replay_mask_rmpad_split = pack_and_scatter(replay_mask) if replay_mask is not None else None
        layers_topk_probs_reshape = (
            pack_and_scatter(layers_topk_probs).permute(1, 0, 2) if layers_topk_probs is not None else None
        )
        layers_native_idx_reshape = (
            pack_and_scatter(native_layers_topk_idx).permute(1, 0, 2) if native_layers_topk_idx is not None else None
        )
        for name, value in (
            ("probabilities", layers_topk_probs_reshape),
            ("native baseline", layers_native_idx_reshape),
        ):
            valid_layer_counts = {
                tf_config.num_layers,
                sum(is_moe_layer(tf_config, i) for i in range(tf_config.num_layers)),
            }
            if value is not None and (
                value.shape[1:] != layers_topk_idx_reshape.shape[1:] or value.shape[0] not in valid_layer_counts
            ):
                raise RuntimeError(
                    f"Router {name} layout does not match routed expert indices: "
                    f"{tuple(value.shape)} != {tuple(layers_topk_idx_reshape.shape)}"
                )

        def set_targets(router, idx, layer_idx):
            router.set_target_indices(layers_topk_idx_reshape[idx].to(torch.int64), replay_mask=replay_mask_rmpad_split)
            router.set_drift_layer_idx(layer_idx)

            def reference_row(value):
                if value is None:
                    return None
                ref_idx = (
                    layer_idx
                    if len(value) == tf_config.num_layers
                    else sum(is_moe_layer(tf_config, i) for i in range(layer_idx))
                )
                return value[ref_idx]

            if layers_topk_probs_reshape is not None:
                router.set_target_probs(reference_row(layers_topk_probs_reshape))
            baseline = reference_row(layers_native_idx_reshape)
            router.set_native_baseline_indices(baseline.to(torch.int64) if baseline is not None else None)

        # When dim-0 covers all layers (e.g. R3, or R2 with all-MoE models),
        # index by absolute layer_idx; otherwise (R2 with mixed dense/MoE),
        # dim-0 only contains MoE layers, index by MoE-layer ordinal.
        index_by_layer = len(layers_topk_idx_reshape) == tf_config.num_layers

        if model is not None:
            model_routers = list(iter_model_routers(model))
            if not model_routers:
                raise RuntimeError("router_replay REPLAY found no routers in the forwarded model.")

            missing_layer_numbers = []
            for layer_number, router in model_routers:
                layer_idx = layer_number - 1
                idx = layer_idx if index_by_layer else sum(1 for i in range(layer_idx) if is_moe_layer(tf_config, i))
                if not 0 <= idx < layers_topk_idx_reshape.shape[0]:
                    missing_layer_numbers.append(layer_number)
                    continue
                set_targets(router, idx, layer_idx)
            if missing_layer_numbers:
                raise RuntimeError(
                    "router_replay REPLAY data does not cover every forwarded MoE layer: "
                    f"missing_layer_numbers={missing_layer_numbers}, route_layers={layers_topk_idx_reshape.shape[0]}, "
                    f"vp_rank={vp_rank}"
                )
            return

        local_rank_info = get_current_rank_layer_info(tf_config, vp_rank)
        offset, end = local_rank_info["start"], local_rank_info["end"]
        router_instances_list = RouterReplayHelper.get_micro_batch_router_list(tf_config, vp_rank)

        # For R2: count MoE layers before `offset` as the starting position.
        moe_idx = sum(1 for i in range(offset) if is_moe_layer(tf_config, i))

        router_offset = 0
        for layer_idx in range(offset, end):
            if not is_moe_layer(tf_config, layer_idx):
                continue
            router = router_instances_list[router_offset]
            idx = layer_idx if index_by_layer else moe_idx
            set_targets(router, idx, layer_idx)
            router_offset += 1
            moe_idx += 1


def iter_model_routers(model):
    """Yield ``(layer_number, RouterReplay)`` for every replay-enabled router owned by ``model``.

    ``model`` is a single module or the list of virtual-pipeline chunks. The process-global
    ``RouterReplay.router_instances`` list can hold more routers than this model has local layers —
    a model that rebuilds its decoder registers a set it then discards — so a positional slice of it
    can address the wrong objects. Walking the forwarded model reaches each layer's own router.
    """
    for chunk in model if isinstance(model, list | tuple) else [model]:
        # Scope to the decoder: MTP layers restart layer numbering at 1, so they alias decoder
        # layers, and the replay tensor carries no MTP rows. ``mtp`` is a sibling of ``decoder``
        # on both GPTModel and HybridModel, the only two classes that build one.
        for module in getattr(chunk, "decoder", chunk).modules():
            router = getattr(module, "router_replay", None)
            if isinstance(module, TopKRouter) and router is not None and module.layer_number is not None:
                yield module.layer_number, router


def set_model_router_replay_action(model, router_replay_action):
    """Set the router replay action on the forwarded model's own routers.

    Mirrors the module walk in ``set_router_replay_data``. Toggling through the positional slice can
    miss the real routers, leaving them stuck in REPLAY_FORWARD so the backward recompute reads a
    stale cross-micro-batch ``target_topk_idx`` instead of popping its own entry from
    ``replay_backward_list``.
    """
    for _, router in iter_model_routers(model):
        router.set_router_replay_action(router_replay_action)


def reorder_and_merge_vpp_layers(
    micro_batch_tensor_list,
    num_microbatches: int,
    vpp_size: int,
    microbatch_group_size_per_vp_stage: int,
    dtype: torch.dtype | None = torch.int16,
) -> torch.Tensor:
    """
    Reorder and merge per-VPP layer blocks into a contiguous layer dimension.

    Given a tensor shaped as [bs*vpp_size, max_token_len, layer_num_per_vpp, topk], this function:
    1) Builds the schedule table for virtual microbatches and reorders the first dimension so that entries
       belonging to the same model chunk (VPP stage) become contiguous.
    2) Reshapes and merges the (vpp_size, layer_num_per_vpp) into a single layer dimension, producing
       [bs, max_token_len, layer_num, topk].

    Args:
        micro_batch_tensor_list : the list of Input tensor.
        num_microbatches (int): Number of microbatches per pipeline stage (bs).
        vpp_size (int): Virtual pipeline parallel size (number of model chunks).
        microbatch_group_size_per_vp_stage (int): Number of consecutive microbatches processed per VPP stage.

    Returns:
        torch.Tensor: Output tensor of shape [bs, max_token_len, layer_num, topk].

    Raises:
        ValueError: If input tensor dimensionality or expected sizes do not match.
        RuntimeError: If the computed output shape is unexpected or the schedule length mismatches.
    """
    # 1) Build schedule table: map each virtual_microbatch_id -> (microbatch_id, model_chunk_id)
    schedule_table = get_schedule_table(num_microbatches, vpp_size, microbatch_group_size_per_vp_stage)
    if len(micro_batch_tensor_list) != len(schedule_table):
        raise RuntimeError(
            "R2 RECORD must capture every scheduled microbatch/chunk, including zero-layer chunks: "
            f"captured={len(micro_batch_tensor_list)}, expected={len(schedule_table)}"
        )

    # 2) Group by model_chunk_id to build reorder indices so entries of the same chunk become contiguous along dim 0
    tensor_by_chunk = [[] for _ in range(vpp_size)]
    mini_tensor_list = []

    for vidx, (_mb, chunk_id) in enumerate(schedule_table):
        tensor_by_chunk[chunk_id].append(micro_batch_tensor_list[vidx])

    if micro_batch_tensor_list[0].is_nested:
        for chunk_id in range(vpp_size):
            mini_tensor_list.append(merge_nested_router_maps(tensor_by_chunk[chunk_id], dtype=dtype))
    else:
        for chunk_id in range(vpp_size):
            mini_tensor_list.append(torch.cat(tensor_by_chunk[chunk_id], dim=0))

    out = torch.cat(mini_tensor_list, dim=2)

    return out


def merge_nested_router_maps(router_maps, dtype: torch.dtype | None = torch.int16) -> torch.Tensor:
    """Flatten micro-batches; pass dtype=None to preserve router probabilities."""
    tensors = [tensor.to(dtype=dtype) for router_map in router_maps for tensor in router_map.unbind()]
    return torch.nested.as_nested_tensor(tensors, layout=torch.jagged)


def get_current_rank_layer_info(tf_config, vp_rank=None):
    # When vp_rank is None, default to the current VP rank (or 0 if VP is disabled).
    """Return the local layer range/count for the current process and the full assignment table.

    Args:
        tf_config: Configuration object used by compute_pipeline_layer_assignment.
        vp_rank (Optional[int]): Explicit virtual pipeline stage rank to query. If None, uses
            mpu.get_virtual_pipeline_model_parallel_rank() when VP is enabled; otherwise 0.

    Returns:
        Tuple[dict, dict]: A tuple of (local_assignment, all_assignments) where local_assignment contains
        keys {"start", "end", "count"} for the current (pp_rank, vp_stage).
    """
    if vp_rank is None:
        vp_rank = 0
    num_layers_to_build = get_num_layers_to_build(tf_config, vp_stage=vp_rank)

    sig = inspect.signature(get_transformer_layer_offset)

    if "vp_stage" in sig.parameters:
        offset = get_transformer_layer_offset(tf_config, vp_stage=vp_rank)
    else:
        offset = get_transformer_layer_offset(tf_config)
    local = {}
    local["start"] = offset
    local["end"] = offset + num_layers_to_build
    local["count"] = num_layers_to_build
    return local


def pp_gather(local_layers_router_map, tf_config):
    """
    Gather local router maps from all PP ranks into a global router map.

    Args:
        local_layers_router_map (torch.Tensor): Local router map of shape
            [bs, max_seq_len, local_num_layers, topk].
        tf_config: Configuration providing pipeline_model_parallel_size.

    Returns:
        torch.Tensor: Global router map of shape [bs, max_seq_len, num_layers, topk] placed on CPU.
    """
    pp_size = tf_config.pipeline_model_parallel_size
    if pp_size <= 1:
        return local_layers_router_map

    pp_group = mpu.get_pipeline_model_parallel_group()
    world_size = torch.distributed.get_world_size(pp_group)
    if world_size != pp_size:
        raise RuntimeError(f"pipeline group size {world_size} does not match configured PP size {pp_size}.")
    if local_layers_router_map.is_nested:
        # all_gather_object preserves each sender's CUDA device, so normalize
        # jagged route maps before concatenating routes from local PP ranks.
        local_layers_router_map = local_layers_router_map.to("cpu")
        layers_topk_idx_global_list = [None] * world_size
        torch.distributed.all_gather_object(layers_topk_idx_global_list, local_layers_router_map, pp_group)
    else:
        # PP stages may own different numbers of MoE layers, including zero. Exchange
        # layer counts, pad only that dimension for NCCL, then remove the padding.
        # NCCL has no int16 datatype, so payloads travel as bit-identical uint8 views.
        payload = local_layers_router_map.to(device_name).contiguous().view(torch.uint8)
        local_layer_count = torch.tensor([local_layers_router_map.shape[2]], dtype=torch.int64, device=payload.device)
        gathered_layer_counts = [torch.empty_like(local_layer_count) for _ in range(world_size)]
        torch.distributed.all_gather(
            tensor=local_layer_count,
            tensor_list=gathered_layer_counts,
            group=pp_group,
            async_op=False,
        )
        layer_counts = [int(count.item()) for count in gathered_layer_counts]
        max_layer_count = max(layer_counts)
        if max_layer_count == 0:
            layers_topk_idx_global_list = [local_layers_router_map for _ in range(world_size)]
        else:
            if payload.shape[2] != max_layer_count:
                padded_shape = list(payload.shape)
                padded_shape[2] = max_layer_count
                padded_payload = torch.zeros(padded_shape, dtype=payload.dtype, device=payload.device)
                padded_payload[:, :, : payload.shape[2], :].copy_(payload)
                payload = padded_payload
            gathered_payloads = [torch.empty_like(payload) for _ in range(world_size)]
            torch.distributed.all_gather(
                tensor=payload,
                tensor_list=gathered_payloads,
                group=pp_group,
                async_op=False,
            )
            layers_topk_idx_global_list = [
                tensor[:, :, :layer_count, :].contiguous().view(local_layers_router_map.dtype)
                for tensor, layer_count in zip(gathered_payloads, layer_counts, strict=True)
            ]
    vp_size = tf_config.virtual_pipeline_model_parallel_size
    if vp_size is not None:
        vpp_router_map_offset = [[] for _ in range(pp_size)]
        for pp_stage in range(pp_size):
            vpp_router_map_offset[pp_stage].append(0)
            for vp_stage in range(vp_size):
                num_layers_to_build = get_moe_num_layers_to_build(tf_config, vp_stage, pp_stage)
                vpp_router_map_offset[pp_stage].append(num_layers_to_build + vpp_router_map_offset[pp_stage][-1])
        layers_topk_idx_global = []
        for vp_stage in range(vp_size):
            for pp_stage in range(pp_size):
                piece = slice(vpp_router_map_offset[pp_stage][vp_stage], vpp_router_map_offset[pp_stage][vp_stage + 1])
                if layers_topk_idx_global_list[pp_stage].is_nested:
                    nested_item = layers_topk_idx_global_list[pp_stage]
                    sliced_tensors = [t[:, piece, :] for t in nested_item.unbind()]
                    sliced_nested = torch.nested.as_nested_tensor(sliced_tensors, layout=torch.jagged)
                    layers_topk_idx_global.append(sliced_nested)
                else:
                    layers_topk_idx_global.append(layers_topk_idx_global_list[pp_stage][:, :, piece, :])
        global_router_map = torch.cat(layers_topk_idx_global, dim=2).to("cpu")
    else:
        global_router_map = torch.cat(layers_topk_idx_global_list, dim=2).to("cpu")

    return global_router_map


def _finalize_drift_stats(stats: dict, tf_config) -> dict | None:
    """All-reduce one stats dict across the MP group and normalize sentinels.

    Shared by the aggregate and the policy-drift component of
    :func:`gather_and_clear_drift_stats`. Returns ``None`` when no tokens
    were compared globally.
    """
    # All-reduce across the model-parallel group (TP×PP) so every rank
    # has the global totals. Different TP ranks see different tokens
    # (sequence parallelism), and different PP ranks see different layers.
    # NOTE: This is a collective op — every rank in the group MUST call it,
    # even those with 0 local stats (e.g. dense-only PP stages), otherwise
    # the all_reduce deadlocks.
    try:
        mp_group = mpu.get_model_parallel_group()
    except Exception:
        mp_group = None

    if mp_group is not None and torch.distributed.get_world_size(mp_group) > 1:
        # NCCL/HCCL process groups only accept accelerator tensors. Keep the
        # floating-point counters together, but reduce top-k separately: it is
        # a model constant, not an additive count.
        count_dtype = torch.float64 if device_name in ("cpu", "cuda") else torch.float32
        tensor = torch.tensor(
            [
                stats["total"],
                stats["exact_match"],
                stats["overlap_sum"],
                stats["topk_regret_sum"],
                stats["topk_regret_sq_sum"],
                stats["mismatch_tokens"],
                stats["first_mismatch_layer_sum"],
                stats["first_mismatch_tokens"],
            ],
            dtype=count_dtype,
            device=device_name,
        )
        topk = torch.tensor([stats["topk"]], dtype=torch.int64, device=device_name)
        regret_absmax = torch.tensor([stats["topk_regret_absmax"]], dtype=count_dtype, device=device_name)
        regret_max = torch.tensor([stats["topk_regret_max"]], dtype=count_dtype, device=device_name)
        regret_min = torch.tensor([stats["topk_regret_min"]], dtype=count_dtype, device=device_name)
        first_mismatch_counts = torch.zeros(tf_config.num_layers, dtype=count_dtype, device=device_name)
        for layer_idx, count in stats["first_mismatch_layer_counts"].items():
            first_mismatch_counts[layer_idx] = count
        # Per-layer severity counters, one row per Transformer layer with
        # columns (total, exact_match, overlap_sum, mismatch_tokens,
        # topk_regret_sum). Rows for layers hosted on other PP stages stay
        # zero locally and are summed into place by the all-reduce below.
        per_layer_counts = torch.zeros(tf_config.num_layers, 5, dtype=count_dtype, device=device_name)
        for layer_idx, layer_stats in stats["per_layer"].items():
            per_layer_counts[layer_idx] = torch.tensor(
                [
                    layer_stats["total"],
                    layer_stats["exact_match"],
                    layer_stats["overlap_sum"],
                    layer_stats["mismatch_tokens"],
                    layer_stats["topk_regret_sum"],
                ],
                dtype=count_dtype,
                device=device_name,
            )
        torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM, group=mp_group)
        torch.distributed.all_reduce(topk, op=torch.distributed.ReduceOp.MAX, group=mp_group)
        torch.distributed.all_reduce(regret_absmax, op=torch.distributed.ReduceOp.MAX, group=mp_group)
        torch.distributed.all_reduce(regret_max, op=torch.distributed.ReduceOp.MAX, group=mp_group)
        torch.distributed.all_reduce(regret_min, op=torch.distributed.ReduceOp.MIN, group=mp_group)
        torch.distributed.all_reduce(first_mismatch_counts, op=torch.distributed.ReduceOp.SUM, group=mp_group)
        torch.distributed.all_reduce(per_layer_counts, op=torch.distributed.ReduceOp.SUM, group=mp_group)
        stats = {
            "total": int(tensor[0].item()),
            "exact_match": int(tensor[1].item()),
            "overlap_sum": float(tensor[2].item()),
            "topk_regret_sum": float(tensor[3].item()),
            "topk_regret_sq_sum": float(tensor[4].item()),
            "topk_regret_absmax": float(regret_absmax.item()),
            "topk_regret_max": float(regret_max.item()),
            "topk_regret_min": float(regret_min.item()),
            "mismatch_tokens": int(tensor[5].item()),
            "first_mismatch_layer_sum": int(tensor[6].item()),
            "first_mismatch_tokens": int(tensor[7].item()),
            "first_mismatch_layer_counts": {
                layer_idx: int(count) for layer_idx, count in enumerate(first_mismatch_counts.tolist()) if count
            },
            "per_layer": {
                layer_idx: {
                    "total": int(row[0]),
                    "exact_match": int(row[1]),
                    "overlap_sum": float(row[2]),
                    "mismatch_tokens": int(row[3]),
                    "topk_regret_sum": float(row[4]),
                }
                for layer_idx, row in enumerate(per_layer_counts.tolist())
                if row[0] > 0
            },
            "topk": int(topk.item()),
        }

    if stats["total"] == 0:
        return None

    # Max/min use sentinels until a mismatch is observed. Do not pass
    # infinities into the generic metric reducer when the batch has none.
    if stats["mismatch_tokens"] == 0:
        stats["topk_regret_absmax"] = 0.0
        stats["topk_regret_max"] = 0.0
        stats["topk_regret_min"] = 0.0
    stats["num_layers"] = tf_config.num_layers
    return stats


def gather_and_clear_drift_stats(tf_config) -> dict | None:
    """Aggregate route-drift stats across all layers and model-parallel ranks.

    Sums the drift accumulators from every ``RouterReplay`` instance,
    all-reduces the totals across the TP×PP (model-parallel) group so every
    rank holds global totals, then clears the per-instance accumulators.
    Both components are reduced: the aggregate vLLM↔Megatron drift and the
    π_old↔π_new native-routing policy drift (fed only when a π_old baseline
    was shipped with the batch).

    Returns aggregate/policy drift counters and formatted ``router_metrics``.
    Drift counters are ``None`` when that comparison saw no tokens; returns
    ``None`` when nothing was compared at all. Router histograms and gate-mass
    moments are additionally merged over DP/CP before computing percentiles.
    """
    stats = _finalize_drift_stats(RouterReplay.get_global_drift_stats(), tf_config)
    policy_stats = _finalize_drift_stats(RouterReplay.get_global_policy_drift_stats(), tf_config)
    count_dtype = torch.float64 if device_name in ("cpu", "cuda") else torch.float32
    router_stats = RouterReplay.get_global_router_stats(tf_config.num_layers, device=device_name, dtype=count_dtype)
    if torch.distributed.is_initialized():
        # MP covers TP x PP; DP-with-CP covers the remaining token shards,
        # including expert-parallel ranks. Merge counts before percentiles.
        for group in (mpu.get_model_parallel_group(), mpu.get_data_parallel_group(with_context_parallel=True)):
            if torch.distributed.get_world_size(group) > 1:
                torch.distributed.all_reduce(router_stats, op=torch.distributed.ReduceOp.SUM, group=group)
    RouterReplay.clear_global_drift_stats()
    router_metrics = format_router_metrics(router_stats)
    if stats is None and policy_stats is None and not router_metrics:
        return None
    return {"drift": stats, "policy_drift": policy_stats, "router_metrics": router_metrics}


def format_drift_metrics(stats: dict, prefix: str = "routing_drift") -> dict[str, list]:
    """Convert drift counts into final ``{prefix}/*`` metric ratios.

    Ratios are computed here, per micro-batch, so only the aggregated
    metrics flow on through the standard pipeline (DP all-gather in
    ``_postprocess_output``, ``chain.from_iterable`` flattening in
    ``train_mini_batch``, then the ``reduce_metrics`` mean). Values are
    wrapped in single-element lists to match the format of other
    per-micro-batch metrics (which are always lists).
    """
    component = prefix.removeprefix("routing_drift").strip("/_")
    layer_prefix = f"{component}_" if component else ""
    prefix = prefix.replace("/", "_")
    total = float(stats["total"])
    topk = float(stats["topk"])
    mismatch = float(stats["mismatch_tokens"])
    result: dict[str, list] = {
        f"{prefix}/exact_match_acc": [float(stats["exact_match"]) / total],
        f"{prefix}/overlap_ratio": [float(stats["overlap_sum"]) / (total * topk)] if topk else [0.0],
    }
    if mismatch:
        regret_mean = float(stats["topk_regret_sum"]) / mismatch
        regret_var = max(float(stats["topk_regret_sq_sum"]) / mismatch - regret_mean**2, 0.0)
        result[f"{prefix}/topk_regret"] = [regret_mean]
        result[f"{prefix}/topk_regret_mean"] = [regret_mean]
        result[f"{prefix}/topk_regret_std"] = [math.sqrt(regret_var)]
        result[f"{prefix}/topk_regret_absmax"] = [float(stats["topk_regret_absmax"])]
        result[f"{prefix}/topk_regret_max"] = [float(stats["topk_regret_max"])]
        # result[f"{prefix}/topk_regret_min"] = [float(stats["topk_regret_min"])]
    first_mismatch_tokens = float(stats.get("first_mismatch_tokens", 0))
    if first_mismatch_tokens:
        layer_counts = stats.get("first_mismatch_layer_counts", {})
        if layer_counts:
            mode_layer, mode_count = max(layer_counts.items(), key=lambda kv: kv[1])
            result[f"{prefix}/first_mismatch_layer_mode"] = [float(mode_layer)]
            result[f"{prefix}/first_mismatch_layer_mode_ratio"] = [mode_count / first_mismatch_tokens]
            for layer_idx, count in layer_counts.items():
                result[f"{layer_prefix}first_mismatch_layer/layer_{layer_idx:02d}_ratio"] = [
                    count / first_mismatch_tokens
                ]
    # Per-layer severity: how hard each MoE layer's routing drifted on its
    # own, independent of where a token's *first* mismatch occurred. Only
    # layers that saw tokens this batch are reported.
    for layer_idx, layer_stats in stats.get("per_layer", {}).items():
        layer_total = float(layer_stats["total"])
        if layer_total <= 0:
            continue
        layer_mismatch = float(layer_stats["mismatch_tokens"])
        result[f"{layer_prefix}mismatch_ratio_per_layer/layer_{layer_idx:02d}"] = [layer_mismatch / layer_total]
        if topk:
            result[f"{layer_prefix}overlap_ratio_per_layer/layer_{layer_idx:02d}"] = [
                float(layer_stats["overlap_sum"]) / (layer_total * topk)
            ]
        if layer_mismatch:
            result[f"{layer_prefix}topk_regret_mean_per_layer/layer_{layer_idx:02d}"] = [
                float(layer_stats["topk_regret_sum"]) / layer_mismatch
            ]
    return result


class RouterReplayHelper:
    """Helper class to query router replay state and locate local RouterReplay instances."""

    @staticmethod
    def get_micro_batch_router_list(tf_config, vp_rank=None):
        """
        Return the list of RouterReplay instances corresponding to the current micro-batch and local
        (pp_rank, vp_stage) layer range.

        Accept either one PP rank's complete registry in local VPP order, or one complete
        model's registry in global layer order. These positional layouts must not contain
        stale routers or routers from other models; use the model-scoped helpers for those cases.

        Args:
            tf_config: Configuration object used to compute layer assignments.
            vp_rank (Optional[int]): Explicit virtual pipeline stage to query. If None, the current VP
                rank from Megatron parallel state is used when available.
        Returns:
            list: A contiguous sublist of RouterReplay.router_instances for the local layer range.
        """
        if not RouterReplay.router_instances:
            return []

        vp_size = tf_config.virtual_pipeline_model_parallel_size or 1
        vp_rank = 0 if vp_rank is None else vp_rank
        if not 0 <= vp_rank < vp_size:
            raise ValueError(f"vp_rank={vp_rank} is outside the configured VPP size {vp_size}.")

        local_counts = [get_moe_num_layers_to_build(tf_config, stage) for stage in range(vp_size)]
        local_total = sum(local_counts)
        global_total = sum(is_moe_layer(tf_config, idx) for idx in range(tf_config.num_layers))
        registry_size = len(RouterReplay.router_instances)
        if registry_size == local_total:
            offset = sum(local_counts[:vp_rank])
        elif registry_size == global_total:
            layer_start = get_current_rank_layer_info(tf_config, vp_rank)["start"]
            offset = sum(is_moe_layer(tf_config, idx) for idx in range(layer_start))
        else:
            raise RuntimeError(
                "router replay registry does not cover a complete local PP/VPP or global model layout: "
                f"registry={registry_size}, local_expected={local_total}, global_expected={global_total}, "
                f"vp_rank={vp_rank}. Use model-scoped replay for non-positional registries."
            )
        return RouterReplay.router_instances[offset : offset + local_counts[vp_rank]]

    @staticmethod
    def _get_action_router_list(tf_config, vp_rank=None, model=None):
        if model is not None:
            return [router for _, router in iter_model_routers(model)]
        return RouterReplayHelper.get_micro_batch_router_list(tf_config, vp_rank)

    @staticmethod
    def is_r2_record_action(tf_config, vp_rank=None, model=None) -> bool:
        """Return True if the current router_replay_action is RECORD (R2) for the local router instances.

        This inspects the first local RouterReplay instance's router_replay_action and compares it to
        RouterReplayAction.RECORD.
        """
        router_instances_list = RouterReplayHelper._get_action_router_list(tf_config, vp_rank, model)
        return bool(router_instances_list) and (
            router_instances_list[0].router_replay_action == RouterReplayAction.RECORD
        )

    @staticmethod
    def is_replay_forward_action(tf_config, vp_rank=None, model=None) -> bool:
        """Return True if the current router_replay_action is REPLAY_FORWARD for the local router instances.

        This inspects the first local RouterReplay instance's router_replay_action and compares it to
        RouterReplayAction.REPLAY_FORWARD.
        """
        router_instances_list = RouterReplayHelper._get_action_router_list(tf_config, vp_rank, model)
        return (
            bool(router_instances_list)
            and router_instances_list[0].router_replay_action == RouterReplayAction.REPLAY_FORWARD
        )

    @staticmethod
    def is_observe_action(tf_config, vp_rank=None, model=None) -> bool:
        """Return whether this stage compares routes without replaying them."""
        router_instances_list = RouterReplayHelper._get_action_router_list(tf_config, vp_rank, model)
        return (
            bool(router_instances_list) and router_instances_list[0].router_replay_action == RouterReplayAction.OBSERVE
        )

    @staticmethod
    def is_replay_backward_action(tf_config, vp_rank=None, model=None) -> bool:
        """Return True if the current router_replay_action is REPLAY_BACKWARD for the local router instances.

        This inspects the first local RouterReplay instance's router_replay_action and compares it to
        RouterReplayAction.REPLAY_BACKWARD.
        """
        router_instances_list = RouterReplayHelper._get_action_router_list(tf_config, vp_rank, model)
        return (
            bool(router_instances_list)
            and router_instances_list[0].router_replay_action == RouterReplayAction.REPLAY_BACKWARD
        )
