# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""speculative attention"""
from . import draft_utils  # noqa: F401
from . import multi_layer_eagle_worker_v2  # noqa: F401
from . import mtp_draft_graph  # noqa: F401

try:
    from . import mtp_eh_norm  # noqa: F401

    mtp_eh_norm.install()
except Exception as _exc:  # pragma: no cover
    import logging

    logging.getLogger(__name__).warning(
        "sglang-kunlun: nextn fused_eh_norm shim install failed: %s", _exc
    )
