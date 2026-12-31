# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Bootstrap helpers that must run before selected SGLang imports."""

from .pre_shim import _kunlun_pre_shim

__all__ = ["_kunlun_pre_shim"]
