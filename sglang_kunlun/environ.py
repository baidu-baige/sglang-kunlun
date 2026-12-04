# Copyright (c) 2026 Baidu, Inc. All rights reserved.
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
"""Kunlun-local environment variables.

Kept out of the sglang main repo: these knobs only exist for the Kunlun
plugin, so they are declared here and read through ``patch_envs``.
"""

from sglang.srt.environ import EnvBool, EnvField, EnvInt

# Temporarily enable _allow_set_name for class definition
original_allow_set_name = EnvField._allow_set_name
EnvField._allow_set_name = True


class Envs:
    """Kunlun-local environ."""

    # Clamp bound applied to the MoE combine output on fp16 models, which keeps
    # sink tokens from overflowing the fp16 range.
    SGLANG_FP16_LIMIT_IN_MOE = EnvInt(10)

    # Enables the int8 x int8 MegaMoE fused kernel (dispatch + both GEMMs +
    # SwiGLU + combine in one kernel). Default False keeps the existing
    # kunlun_ops path unchanged.
    SGLANG_OPT_USE_INT8_MEGA_MOE = EnvBool(False)
    # Enables the int8 x int4 MegaMoE fused kernel (W4A8: packed int4 weights
    # with int8 activations), replacing the deepep dispatch/GEMM/combine trio.
    # Requires the compressed-tensors int4 weights (XSGL_MOE_W4A8 path).
    SGLANG_OPT_USE_INT4_MEGA_MOE = EnvBool(False)
    # Per-rank capacity of the MegaMoE symmetric buffer (in tokens). Shared by
    # the int8 and int4 fused kernels (both quantize activations to int8).
    # Must be >= max prefill tokens per rank per step.
    SGLANG_OPT_INT8_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK = EnvInt(2048)
    # Shared experts fused into the MegaMoE kernel as a dense phase
    # (`shared_l1_weights` / `shared_l2_weights`), so they cost no separate
    # GEMM and no dispatch/combine traffic. Requires a kernel library build
    # that exposes the shared-phase interface; older builds raise TypeError on
    # the extra kwargs. Only takes effect when one of the mega kernels above is
    # enabled.
    SGLANG_OPT_MEGA_MOE_FUSE_SHARED = EnvBool(True)


envs = Envs()

# Restore the original value
EnvField._allow_set_name = original_allow_set_name
