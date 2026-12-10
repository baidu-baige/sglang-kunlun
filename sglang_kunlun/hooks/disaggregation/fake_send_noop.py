"""Skip the numpy-array stringification inside FakeKVReceiver.send_metadata.

Upstream ``sglang/srt/disaggregation/fake/conn.py`` logs the metadata it
"sent" via an f-string::

    logger.debug(
        f"FakeKVReceiver send_metadata with kv_indices: {kv_indices}, "
        f"aux_index: {aux_index}, state_indices: {state_indices}"
    )

The f-string is evaluated unconditionally, before ``logger.debug`` decides
whether DEBUG is even enabled.  Every fake-transfer admission therefore
stringifies the whole page-index array (and the state indices) through numpy's
``arrayprint`` recursion.

This hook replaces ``send_metadata`` with the identical body minus that one
log line.  Nothing else changes: the fake receiver's send is a no-op aside
from ``has_sent_metadata = True``, so dropping the formatting cannot alter
behaviour.
"""

from __future__ import annotations

from sglang.srt.plugins.hook_registry import HookType, plugin_hook


def _fake_send_metadata(
    self,
    kv_indices,
    aux_index=None,
    state_indices=None,
    decode_prefix_len=None,
):
    """Upstream body verbatim, minus the unconditional debug f-string."""
    self.has_sent_metadata = True


plugin_hook(
    "sglang.srt.disaggregation.fake.conn.FakeKVReceiver.send_metadata",
    type=HookType.REPLACE,
)(_fake_send_metadata)
