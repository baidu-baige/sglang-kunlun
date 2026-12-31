# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Hardware platform entry point for the Kunlun SGLang plugin."""

from sglang_kunlun import _kunlun_pre_shim

_kunlun_pre_shim()

from .device import KunlunDeviceMixin
from .srt import KunlunSRTPlatform, activate

__all__ = ["KunlunDeviceMixin", "KunlunSRTPlatform", "activate"]
