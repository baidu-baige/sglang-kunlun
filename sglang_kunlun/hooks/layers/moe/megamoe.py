"""MegaMoE model-runner pre-allocation hook on Kunlun XPU."""

from sglang.srt.plugins.hook_registry import HookType, plugin_hook


@plugin_hook(
    "sglang.srt.layers.moe.mega_moe.allocate_mega_moe_buffers",
    type=HookType.AROUND,
)
def allocate_mega_moe_buffers_kunlun(original_fn, model, *args, **kwargs):
    """Allocate Kunlun hydrax symmetric workspaces before KV sizing and capture."""
    from sglang_kunlun.hooks.layers.moe import mega_moe

    if mega_moe.mega_moe_enabled():
        mega_moe.allocate_buffers_for_model(model)
    return original_fn(model, *args, **kwargs)
