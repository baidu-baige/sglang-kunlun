"""speculative attention"""
import importlib
import sglang.srt.speculative as upstream_speculative

# HookRegistry resolves dotted targets through parent-module attributes.
upstream_speculative.eagle_worker_v2 = importlib.import_module(
    "sglang.srt.speculative.eagle_worker_v2"
)
# 同理，dspark_precision 挂的是 dspark_components 下的子模块，而
# dspark_components/__init__.py 是空的，不 import 一下 pkgutil.resolve_name 找不到。
_dspark_components = importlib.import_module(
    "sglang.srt.speculative.dspark_components"
)
for _name in ("dspark_worker_v2", "dspark_draft_sampler"):
    setattr(
        _dspark_components,
        _name,
        importlib.import_module(f"sglang.srt.speculative.dspark_components.{_name}"),
    )
# dspark_num_token_h2d 钩的是 dspark_draft 的模块级函数
# `_make_num_token_non_padded`，同样先 import 一下让 resolve_name 能取到。
importlib.import_module("sglang.srt.speculative.dspark_components.dspark_draft")
# 同理：kernels/kernel_ops.py 的 MarkovSampleStep.execute 钩子挂在 dspark 包下的
# markov_sample 子模块上，而 dspark/__init__.py 不会把它导出。
importlib.import_module("sglang.kernels.ops.speculative.dspark.markov_sample")
# dflash_info_v2 同样要挂成 sglang.srt.speculative 的属性才能被解析。
upstream_speculative.dflash_info_v2 = importlib.import_module(
    "sglang.srt.speculative.dflash_info_v2"
)
# reject_sampling 挂的是 sglang.kernels 下的模块，同样先 import 让
# pkgutil.resolve_name 能解析到。
importlib.import_module("sglang.kernels.ops.speculative.reject_sampling")
importlib.import_module("sglang.kernels.ops.speculative.dspark.dspark_accept")
importlib.import_module(
    "sglang.srt.model_executor.runner_backend.full_cuda_graph_backend"
)
importlib.import_module("sglang.kernels.ops.speculative.tree")
importlib.import_module("sglang.kernels.ops.speculative.eagle")
importlib.import_module("sglang.kernels.ops.speculative.sampling")

from . import dflash_info_v2  # noqa: E402,F401
from . import draft_utils  # noqa: E402,F401
from . import dspark_draft_backend  # noqa: E402,F401
from . import dspark_greedy_graph  # noqa: E402,F401
from . import dspark_num_token_h2d  # noqa: E402,F401
from . import dspark_post_markov  # noqa: E402,F401
from . import dspark_precision  # noqa: E402,F401
from . import dspark_torch_dispatch  # noqa: E402,F401
from . import dspark_xpu_ops  # noqa: E402,F401  must come after dspark_torch_dispatch
from . import eagle_worker_v2  # noqa: E402,F401
from . import multi_layer_eagle_worker_v2  # noqa: E402,F401
from . import reject_sampling  # noqa: E402,F401
from sglang_kunlun.kernels.speculative import spec_tree_kernels  # noqa: E402,F401
