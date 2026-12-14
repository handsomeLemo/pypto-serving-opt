# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""W8A8 loader registration without FP8/FP4 casts or eager full-model tensors."""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path

import torch

from serving._support.config_types import LoadedModel, ModelConfig, RuntimeConfig, RuntimeModel
from serving._support.model_family import (
    is_deepseek_v41_a3_config,
    is_deepseek_v41_config,
    read_model_config,
)
from serving._support.model_loader import SafetensorsDirectoryLoader, _build_layer_specs
from serving._support.tokenizer import load_tokenizer

from .config import A3Config
from .source import KernelSource
from .weights import A3Checkpoint


class DeepSeekV41A3DirectoryLoader(SafetensorsDirectoryLoader):
    format_names = ("deepseek_v41_a3", "deepseek-v41-a3", "dsv41-a3-w8a8")

    def _recognises(self, model_path: Path):
        if os.environ.get("DSV41_TORCH_EAGER_EXECUTOR"):
            config = read_model_config(model_path)
            return is_deepseek_v41_config(config) or is_deepseek_v41_a3_config(config)
        return is_deepseek_v41_a3_config(read_model_config(model_path))

    def load(self, request):
        source = KernelSource.resolve(request.loader_options.get("pypto_lib_root"))
        checkpoint = A3Checkpoint(request.model_dir, source)
        receipt = checkpoint.validate()
        raw, text = checkpoint.raw, checkpoint.text
        tokenizer = load_tokenizer(request.model_dir)
        C = source.config
        runtime = request.runtime_config or RuntimeConfig(
            page_size=C.BLOCK_SIZE, max_seq_len=256, max_num_batched_tokens=source.network_capacity())
        if os.environ.get("DSV41_TORCH_EAGER_EXECUTOR"):
            chunk_tokens = runtime.max_prefill_tokens_per_request or runtime.max_num_batched_tokens
        else:
            capacity = A3Config.from_source(source, max_num_seqs=runtime.max_batch_size,
                                             max_context=runtime.max_seq_len,
                                             step_tokens=runtime.max_num_batched_tokens * max(runtime.kv_cache_groups[0].num_partitions if runtime.kv_cache_groups else 1, 1),
                                             chunk_tokens=runtime.max_prefill_tokens_per_request,
                                             active_dp=runtime.kv_cache_groups[0].num_partitions if runtime.kv_cache_groups else None)
            chunk_tokens = capacity.chunk_tokens
        if (runtime.device != "cpu" or runtime.page_size != C.BLOCK_SIZE
                or runtime.kv_dtype != "bfloat16" or runtime.weight_dtype != "bfloat16"):
            raise ValueError("A3 requires CPU checkpoint staging, native pages and BF16 KV/activation metadata")
        if runtime.num_speculative_tokens:
            raise ValueError("A3 speculative decoding is not supported")
        runtime = replace(runtime, max_prefill_tokens_per_request=chunk_tokens,
                          requires_homogeneous_prefill_decode=True, supports_async_scheduling=True)
        config = ModelConfig(
            model_id=request.model_id, architecture=raw["architectures"][0],
            vocab_size=text["vocab_size"], hidden_size=text["hidden_size"],
            intermediate_size=text["moe_intermediate_size"], num_hidden_layers=text["num_hidden_layers"],
            num_attention_heads=text["num_attention_heads"], num_key_value_heads=text["num_key_value_heads"],
            head_dim=text["head_dim"], max_position_embeddings=text["max_position_embeddings"],
            rms_norm_eps=text["rms_norm_eps"], rope_theta=text["rope_theta"],
            bos_token_id=raw["bos_token_id"], eos_token_id=raw["eos_token_id"], pad_token_id=raw["pad_token_id"],
            torch_dtype="bfloat16")
        empty = torch.empty((0, config.hidden_size), dtype=torch.bfloat16)
        model = RuntimeModel(config=config, runtime=runtime, embed_tokens=empty,
                             final_norm_weight=torch.empty(0, dtype=torch.bfloat16), lm_head=empty,
                             extra=dict(family="deepseek_v41_a3", checkpoint_format="ecotech-w8a8-dynamic",
                                        model_dir=str(checkpoint.directory), kernel_root=str(source.root),
                                        kernel_weight_layout=C.WEIGHT_LAYOUT_VERSION,
                                        kernel_cache_layout=C.CACHE_LAYOUT_VERSION,
                                        checkpoint_identity=receipt,
                                        generation_ready=True))
        return LoadedModel(model_id=request.model_id, model_dir=str(checkpoint.directory), config=config,
                           tokenizer=tokenizer, layer_specs=_build_layer_specs(config), runtime_model=model)
