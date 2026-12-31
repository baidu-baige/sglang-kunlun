# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""Check GLM-5.3 installed distributions and extension markers without a device."""
from importlib import metadata, util
import mmap
from pathlib import Path
import sys
import sysconfig


REQUIRED = {
    "cocopod": (
        "mla_decode_compact_indices", "mla_v_correction_bmm", "sparse_attn_fwd",
        "get_symm_buffer", "int8_int4_mega_moe", "int8_int8_mega_moe",
        "glm53_fused_mqa_logits_topk_prefill", "glm53_fused_mqa_logits_topk_decode",
    ),
    "xspeedgate_ops": ("transform_index_page_table_decode",),
}


def check_extension(path, names):
    """Check that the extension binary contains every required marker."""
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        missing = [name for name in names if data.find(name.encode()) < 0]
    if missing:
        raise RuntimeError(f"{path}: missing markers: {', '.join(missing)}")


def check(torch_version):
    """Verify the GLM-5.3 runtime versions and native operator markers."""
    if sys.version_info[:2] != (3, 10) or torch_version.split("+")[0] != "2.9.0":
        raise RuntimeError("Expected Python 3.10 and Torch 2.9.0")
    versions = {
        "torch": torch_version, "kunlun-ops": "0.1.239+6fad3f1b",
        "xspeedgate-ops": "1.8.1+54094a6.torch29", "sgl-kernel": "0.3.21",
        "sglang": "0.5.17", "transformers": "5.8.1", "flashinfer-python": "0.6.12",
        "apache-tvm-ffi": "0.1.9", "xgrammar": "0.2.1",
    }
    for name, expected in versions.items():
        actual = metadata.version(name)
        if actual != expected:
            raise RuntimeError(f"{name}: expected {expected}, got {actual}")
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    for package, extension in (("sgl_kernel", "common_ops"), ("cocopod", "cocopod"),
                               ("xspeedgate_ops", "xspeedgate_ops")):
        spec = util.find_spec(package)
        if not spec or not spec.origin:
            raise RuntimeError(f"Package not found: {package}")
        check_extension(Path(spec.origin).with_name(extension + suffix), REQUIRED.get(package, ()))
    print("GLM-5.3 package versions and extension markers verified")


if __name__ == "__main__":
    check(sys.argv[1])
