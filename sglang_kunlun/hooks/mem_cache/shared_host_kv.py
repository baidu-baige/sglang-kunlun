"""Shared host KV storage for MLA-style HiCache (DeepSeek V4 / GLM5-DSA).

This feature is opt-in.  When enabled, every rank in one replicated attention
group maps the same host allocation, while only the group leader performs D2H
writes (unless ``d2h_shard_scope`` is active for sharded D2H).  Cross-node
replicated groups are automatically split into node-local ``/dev/shm``
subgroups while preserving a single global leader for L3 backup deduplication
and an optional cross-node ``hicache_l2_ag`` communicator for sharded H2D.

Rank-partitioned pools (``--enable-dsa-cache-layer-split``, ``dcp_size > 1``)
and Decode HiSparse (``--enable-hisparse``) are explicitly excluded so ranks
never share or overwrite incompatible host pools.
"""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import glob
import hashlib
import logging
import mmap
import os
import platform
import random
import socket
from dataclasses import dataclass
from typing import Optional

import torch

from sglang.srt.utils import get_bool_env_var

logger = logging.getLogger(__name__)

ENABLED = get_bool_env_var("HICACHE_SHARED_HOST_KV", "false")
VERIFY = get_bool_env_var("HICACHE_SHARED_VERIFY", "false")
SHARED_DIR = os.environ.get("HICACHE_SHARED_DIR", "/dev/shm")
ENV_H2D_ALLGATHER_CROSS_NODE = "HICACHE_H2D_ALLGATHER_CROSS_NODE"
_HUGE_PAGE_SIZE = 2 * 1024 * 1024
_MADV_HUGEPAGE = 14
_NMAX = 256
_NWORDS = _NMAX // (8 * ctypes.sizeof(ctypes.c_ulong))
_MEMPOLICY_SYSCALLS = {
    "x86_64": {"set_mempolicy": 238, "get_mempolicy": 239},
    "aarch64": {"set_mempolicy": 237, "get_mempolicy": 236},
}
_MEMPOLICY_SYS = _MEMPOLICY_SYSCALLS.get(platform.machine())

_active = False
_configured = False
_tp_rank = 0
_tp_group = None
_global_rank = 0
_global_group = None
_node_split = False
_group_source = "unknown"
_local_members: list[int] = []
_global_members: list[int] = []
_allgather_group = None
_allgather_coordinator = None
_allgather_cross_node = False
_d2h_sharding = False
_tag = "sgl_hicache_shared"
_allocation_id = 0
_mappings: list["_Mapping"] = []
# Pending prefetch-allocation agreement digest, compared once per scheduling
# pass; see ``verify_accumulate`` / ``verify_flush``.
_verify_count = 0
_verify_digest = 0


@dataclass
class _Mapping:
    tensor: Optional[torch.Tensor]
    mapping: mmap.mmap
    registered: bool
    base: int = 0
    span: int = 0
    # Byte view over the whole padded span, used for DMA registration.
    span_tensor: Optional[torch.Tensor] = None


def is_enabled() -> bool:
    """Return whether shared host KV is enabled by environment configuration."""
    return ENABLED


def is_configured() -> bool:
    """Return whether shared host KV has finished startup/lazy configuration."""
    return _configured


def active() -> bool:
    """Return whether shared host KV is currently active for this rank."""
    return _active


def disable(reason: str = "") -> None:
    """Mark shared host KV as configured-and-disabled so lazy init skips it."""
    global _active, _configured
    global _allgather_group, _allgather_coordinator, _allgather_cross_node
    _configured = True
    _active = False
    _allgather_group = None
    _allgather_coordinator = None
    _allgather_cross_node = False
    if reason:
        logger.warning("HiCache L2 shared host KV disabled: %s", reason)


def is_leader() -> bool:
    """Return whether this rank owns writes to the local shared host KV."""
    return _active and _tp_rank == 0


def is_global_leader() -> bool:
    """Return whether this rank owns cross-node replicated writes (e.g. L3 backup).

    When a cross-node replicated group is split into node-local sharing
    subgroups, each node has its own ``is_leader()`` (responsible for local
    ``/dev/shm`` creation, L2 D2H, and L3 prefetch reads), while only rank 0 of
    the unsplit replicated group is the global leader so L3 backups are not
    duplicated once per node.  When no split occurred, this delegates directly
    to ``is_leader()``.
    """
    if not _node_split:
        return is_leader()
    return _active and _global_rank == 0


def is_node_split() -> bool:
    """Return whether the sharing group was split into node-local subgroups."""
    return _active and _node_split


def local_leader_global_rank() -> int:
    """Global rank of the local sharing group's leader, or 0 when inactive."""
    if not _active:
        return 0
    if _local_members:
        return _local_members[0]
    return 0


def global_leader_global_rank() -> int:
    """Global rank of the unsplit replicated group's leader, or 0 when inactive."""
    if not _active:
        return 0
    if _global_members:
        return _global_members[0]
    return local_leader_global_rank()


def group_size() -> int:
    """Number of ranks sharing one host allocation, or 1 when inactive.

    Co-located ranks in one sharing group map the same host buffer, so the
    group counts as a single host-memory consumer.
    """
    if not _active or _tp_group is None:
        return 1
    return max(torch.distributed.get_world_size(group=_tp_group), 1)


def group_rank() -> int:
    """This rank's index inside its sharing group, or 0 when inactive."""
    return _tp_rank if _active else 0


def skip_write() -> bool:
    """Return whether this rank must skip host KV writes.

    Normally only the group leader writes the shared buffer. While a sharded
    D2H batch is in flight every rank writes, just a disjoint slice of the
    pages, so the short-circuit has to lift -- otherwise the followers' shards
    never land and seven eighths of the batch is silently lost.
    """
    return _active and _tp_rank != 0 and not _d2h_sharding


@contextlib.contextmanager
def d2h_shard_scope():
    """Mark the window in which ``skip_write`` must let every rank write.

    Scoped rather than a plain flag because a batch can decline to shard (too
    few pages, an unsupported pool) and must then fall straight back to
    leader-only writes; a process-wide flag would leave the followers writing
    the *whole* batch instead.
    """
    global _d2h_sharding
    previous = _d2h_sharding
    _d2h_sharding = True
    try:
        yield
    finally:
        _d2h_sharding = previous


def _barrier() -> None:
    if _tp_group is not None:
        torch.distributed.barrier(group=_tp_group)


def _all_true(value: bool) -> bool:
    if _tp_group is None:
        return value
    result = torch.tensor([int(value)], dtype=torch.int32)
    torch.distributed.all_reduce(
        result, op=torch.distributed.ReduceOp.MIN, group=_tp_group
    )
    return bool(result.item())


def _node_name() -> str:
    return platform.node() or socket.gethostname()


def _node_digest(name: Optional[str] = None) -> int:
    resolved = _node_name() if name is None else name
    return int(hashlib.sha1(resolved.encode()).hexdigest()[:15], 16)


def _same_node(group=None) -> bool:
    target = _tp_group if group is None else group
    if target is None:
        return True
    value = torch.tensor([_node_digest()], dtype=torch.int64)
    minimum, maximum = value.clone(), value.clone()
    torch.distributed.all_reduce(
        minimum, op=torch.distributed.ReduceOp.MIN, group=target
    )
    torch.distributed.all_reduce(
        maximum, op=torch.distributed.ReduceOp.MAX, group=target
    )
    return int(minimum.item()) == int(maximum.item())


def _safe_group_ranks(group) -> list[int]:
    if group is None:
        return []
    try:
        return sorted(int(r) for r in torch.distributed.get_process_group_ranks(group))
    except Exception:
        return []


def _discover_node_local_members(group) -> list[int]:
    """Return sorted global ranks in ``group`` that share this rank's host.

    Uses an ``int64`` CPU-tensor ``all_gather`` over ``group`` (which is a Gloo
    CPU group) so it never touches the default device communicator.
    """
    world_size = torch.distributed.get_world_size(group=group)
    my_global_rank = torch.distributed.get_rank()
    my_digest = _node_digest()
    local_pair = torch.tensor([my_global_rank, my_digest], dtype=torch.int64)
    gathered = [torch.empty(2, dtype=torch.int64) for _ in range(world_size)]
    torch.distributed.all_gather(gathered, local_pair, group=group)
    members = sorted(
        int(entry[0].item())
        for entry in gathered
        if int(entry[1].item()) == my_digest
    )
    return members


def _split_group_by_node(group):
    """Split a cross-node CPU sharing group into node-local Gloo subgroups.

    Returns ``(local_rank, local_group, local_members)`` or raises
    ``RuntimeError`` collectively if any rank cannot form a valid uniform
    node-local subgroup of size > 1.
    """
    local_members = _discover_node_local_members(group)
    world = torch.distributed.get_world_size()
    me = torch.distributed.get_rank()
    tiling = _group_tiling(local_members, world) if len(local_members) > 1 else None
    local_ok = tiling is not None and local_members in tiling and me in local_members

    # Check agreement across ``group`` BEFORE calling world-collective
    # ``new_group`` so a bad/asymmetric topology fails fast instead of hanging.
    ok_tensor = torch.tensor([int(local_ok)], dtype=torch.int32)
    torch.distributed.all_reduce(
        ok_tensor, op=torch.distributed.ReduceOp.MIN, group=group
    )
    if not bool(ok_tensor.item()):
        raise RuntimeError(
            "HICACHE_SHARED_HOST_KV cannot split cross-node sharing group into "
            f"uniform node-local subgroups: node={_node_name()}, "
            f"local_members={local_members}, world={world}. Each node must "
            "hold >1 rank in a uniform tiling to share /dev/shm."
        )

    assert tiling is not None
    try:
        backend = torch.distributed.get_backend(group)
    except Exception:
        backend = "gloo"

    local_group = None
    for ranks in tiling:
        created = torch.distributed.new_group(ranks=ranks, backend=backend)
        if me in ranks:
            local_group = created

    if local_group is None:
        raise RuntimeError(
            f"HICACHE_SHARED_HOST_KV failed to create node-local subgroup for "
            f"rank {me} (local_members={local_members})"
        )
    return local_members.index(me), local_group, local_members


def _host_register(tensor: torch.Tensor) -> None:
    cudart = getattr(torch.cuda, "cudart", None)
    if cudart is None:
        raise RuntimeError("torch.cuda.cudart is unavailable")
    api = cudart()
    register = getattr(api, "cudaHostRegister", None)
    if register is None:
        raise RuntimeError("cudaHostRegister is unavailable in the Kunlun runtime")
    size = tensor.numel() * tensor.element_size()
    rc = int(register(tensor.data_ptr(), size, 0))
    if rc != 0:
        raise RuntimeError(f"cudaHostRegister failed: rc={rc}, size={size}")


def _host_unregister(tensor: torch.Tensor) -> None:
    try:
        api = torch.cuda.cudart()
        unregister = getattr(api, "cudaHostUnregister", None)
        if unregister is not None:
            unregister(tensor.data_ptr())
    except Exception:
        logger.debug("Failed to unregister shared host KV", exc_info=True)


def _advise_hugepage(mapping: mmap.mmap, length: int) -> None:
    """Request transparent huge pages for a shared-memory mapping.

    ``/dev/shm`` must be mounted with ``huge=advise`` (or ``huge=always``).
    This is only a kernel hint: the mapping may still be backed by 4 KiB
    pages because of memory pressure, alignment, or runtime restrictions.
    """
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        madvise = libc.madvise
        madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        madvise.restype = ctypes.c_int
        address = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
        rc = madvise(
            ctypes.c_void_p(address),
            ctypes.c_size_t(length),
            _MADV_HUGEPAGE,
        )
        if rc != 0:
            logger.warning(
                "madvise(MADV_HUGEPAGE) failed for shared host KV: errno=%d",
                ctypes.get_errno(),
            )
    except Exception:
        logger.warning(
            "madvise(MADV_HUGEPAGE) is unavailable; shared host KV may use "
            "4 KiB pages",
            exc_info=True,
        )


def _online_numa_nodes() -> list[int]:
    nodes = []
    for path in glob.glob("/sys/devices/system/node/node[0-9]*"):
        try:
            nodes.append(int(os.path.basename(path)[4:]))
        except ValueError:
            pass
    return sorted(nodes) or [0]


def _numa_node_mask():
    mask = (ctypes.c_ulong * _NWORDS)()
    for node in _online_numa_nodes():
        if node < _NMAX:
            mask[node // 64] |= 1 << (node % 64)
    return mask


def _mempolicy_syscall(number, *args):
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.syscall.restype = ctypes.c_long
    return libc.syscall(ctypes.c_long(number), *args)


def _set_mempolicy_interleave():
    """Temporarily interleave newly faulted shmem pages across NUMA nodes."""
    if _MEMPOLICY_SYS is None:
        return None
    try:
        previous_mode = ctypes.c_int(0)
        previous_mask = (ctypes.c_ulong * _NWORDS)()
        rc = _mempolicy_syscall(
            _MEMPOLICY_SYS["get_mempolicy"],
            ctypes.byref(previous_mode),
            ctypes.cast(previous_mask, ctypes.c_void_p),
            ctypes.c_ulong(_NMAX),
            ctypes.c_void_p(0),
            ctypes.c_ulong(0),
        )
        saved = (
            (previous_mode.value, previous_mask)
            if rc == 0
            else ("__default__", None)
        )
        rc = _mempolicy_syscall(
            _MEMPOLICY_SYS["set_mempolicy"],
            ctypes.c_int(3),  # MPOL_INTERLEAVE
            ctypes.cast(_numa_node_mask(), ctypes.c_void_p),
            ctypes.c_ulong(_NMAX),
        )
        if rc != 0:
            logger.warning(
                "set_mempolicy(MPOL_INTERLEAVE) failed for shared host KV: errno=%d",
                ctypes.get_errno(),
            )
            return None
        return saved
    except Exception:
        logger.warning(
            "NUMA interleave is unavailable for shared host KV",
            exc_info=True,
        )
        return None


def _restore_mempolicy(saved) -> None:
    if saved is None or _MEMPOLICY_SYS is None:
        return
    try:
        mode, mask = saved
        if mode == "__default__" or mode == 0:
            _mempolicy_syscall(
                _MEMPOLICY_SYS["set_mempolicy"],
                ctypes.c_int(0),
                ctypes.c_void_p(0),
                ctypes.c_ulong(0),
            )
        else:
            _mempolicy_syscall(
                _MEMPOLICY_SYS["set_mempolicy"],
                ctypes.c_int(mode),
                ctypes.cast(mask, ctypes.c_void_p),
                ctypes.c_ulong(_NMAX),
            )
    except Exception:
        logger.debug("Failed to restore NUMA memory policy", exc_info=True)


def _format_bytes(nbytes: int) -> str:
    if nbytes >= 1024**3:
        return f"{nbytes / 1024**3:.2f} GiB"
    if nbytes >= 1024**2:
        return f"{nbytes / 1024**2:.2f} MiB"
    return f"{nbytes} B"


def _format_parallel_summary(parallel) -> str:
    fields = (
        ("tp", getattr(parallel, "tp_size", None)),
        ("dp", getattr(parallel, "dp_size", None)),
        ("pp", getattr(parallel, "pp_size", None)),
        ("attn_tp", getattr(parallel, "attn_tp_size", None)),
        ("attn_cp", getattr(parallel, "attn_cp_size", None)),
        ("dp_attn", getattr(parallel, "enable_dp_attention", None)),
        ("nnodes", getattr(parallel, "nnodes", None)),
    )
    return " ".join(f"{k}={v}" for k, v in fields if v is not None)


def _skip_reason(parallel, memory=None, kvcache=None) -> Optional[str]:
    """Return a reason to disable shared host KV, or ``None`` if sharing is safe.

    Three configurations break the shared host KV invariant (byte-identical host
    pages across the sharing group, managed by the HiCache host allocator):
      1. ``--enable-dsa-cache-layer-split``: CP ranks own disjoint layer subsets.
      2. ``dcp_size > 1``: ranks keep disjoint physical token slots.
      3. ``--enable-hisparse``: Decode HiSparse manages its own host-tier radix
         arena and IBGDA MR lifecycle.
    """
    if getattr(kvcache, "layer_shard_enabled", False) or getattr(
        parallel, "enable_dsa_cache_layer_split", False
    ):
        return (
            "DSA cache layer split (--enable-dsa-cache-layer-split) holds "
            "disjoint layer subsets per CP rank"
        )
    if (
        getattr(parallel, "dcp_enabled", False)
        or getattr(parallel, "attn_dcp_size", 1) > 1
        or getattr(parallel, "dcp_size", 1) > 1
    ):
        return "DCP (dcp_size > 1) partitions host slots across ranks"
    if getattr(memory, "enable_hisparse", False) or (
        kvcache is not None and "HiSparse" in type(kvcache).__name__
    ):
        return "Decode HiSparse (--enable-hisparse) owns its host-radix arena"
    return None


def h2d_allgather_cross_node_enabled() -> bool:
    """Whether ``HICACHE_H2D_ALLGATHER`` spans the full cross-node replicated group.

    Defaults to ``True``: when a replicated group spans multiple nodes (e.g.
    2 nodes x 4 cards on a cross-node XLINK supernode), each node still holds
    its own identical ``/dev/shm`` host KV copy, so sharding H2D across all
    ``world`` ranks halves each node's Host->Device PCIe read volume while
    keeping ``/dev/shm`` allocation, L3 prefetch, and D2H sharding node-local.
    Set ``HICACHE_H2D_ALLGATHER_CROSS_NODE=0`` to restrict H2D All-Gather to
    the node-local subgroup.
    """
    if ENV_H2D_ALLGATHER_CROSS_NODE in os.environ:
        return get_bool_env_var(ENV_H2D_ALLGATHER_CROSS_NODE, "true")
    # Default to node-local All-Gather when MegaMoE switch fabric is active on
    # multi-node P900 to avoid KL-switch contention/deadlock across nodes.
    if get_bool_env_var("MEGA_MOE_USE_SWITCH", "false") or get_bool_env_var(
        "SGLANG_KUNLUN_MEGA_MOE_PREFILL", "false"
    ):
        return False
    return True


def allgather_group_size() -> int:
    """World size of the dedicated H2D All-Gather communicator, or ``group_size()``."""
    if _allgather_coordinator is not None:
        ws = getattr(_allgather_coordinator, "world_size", None)
        if ws is not None:
            return max(int(ws), 1)
    if _allgather_group is not None:
        try:
            return max(torch.distributed.get_world_size(group=_allgather_group), 1)
        except Exception:
            pass
    return group_size()


def is_allgather_cross_node() -> bool:
    """Return whether the active H2D All-Gather communicator spans multiple nodes."""
    return _active and _allgather_cross_node


def _hicache_parallel_policy_summary() -> str:
    """Describe active L2/L3 HiCache transfer parallelism for startup logs."""
    local_leader = local_leader_global_rank()
    global_leader = global_leader_global_rank()
    local_size = group_size()
    d2h_shard = get_bool_env_var("HICACHE_D2H_SHARD", "false")
    h2d_ag = get_bool_env_var("HICACHE_H2D_ALLGATHER", "false")
    d2h_policy = (
        f"sharded({local_size} ranks)"
        if d2h_shard
        else f"leader_only(global_rank={local_leader})"
    )
    ag_size = allgather_group_size()
    ag_scope = "cross_node" if _allgather_cross_node else "node_local"
    h2d_policy = (
        f"allgather(group=hicache_l2_ag, size={ag_size}, scope={ag_scope})"
        if (h2d_ag and _allgather_group is not None)
        else "independent_per_rank"
    )
    l3_prefetch = f"local_leader_only(global_rank={local_leader})"
    l3_backup = f"global_leader_only(global_rank={global_leader})"
    return (
        f"d2h={d2h_policy}, h2d={h2d_policy}, "
        f"l3_prefetch={l3_prefetch}, l3_backup={l3_backup}"
    )


def configure(
    tp_rank: int,
    tp_group,
    *,
    group_source: str = "unknown",
    parallel_summary: Optional[str] = None,
) -> None:
    """Enable shared mode for the current replicated HiCache group.

    The capability checks and the tag exchange are collective.  If the feature
    is explicitly enabled but the host setup is invalid, all ranks fail before
    any host pool is constructed.

    When ``tp_group`` spans multiple nodes (e.g. 2 nodes x 4 GPUs with TP=8,
    DP=1), the group is automatically split into node-local Gloo subgroups so
    each node shares one ``/dev/shm`` host pool among its co-located ranks
    while keeping rank 0 of the unsplit group as ``is_global_leader()`` for
    L3 backup deduplication. When ``HICACHE_H2D_ALLGATHER_CROSS_NODE`` is
    enabled (default), the H2D All-Gather communicator spans the full unsplit
    replicated group so each node reads only its share from local ``/dev/shm``.
    """
    global _active, _configured, _tp_rank, _tp_group, _global_rank, _global_group
    global _node_split, _group_source, _local_members, _global_members
    global _tag, _allgather_group, _allgather_coordinator, _allgather_cross_node
    _configured = True
    _tp_rank, _tp_group = tp_rank, tp_group
    _global_rank, _global_group = tp_rank, tp_group
    _node_split = False
    _group_source = group_source
    _local_members = []
    _global_members = []
    _active = False
    _allgather_group = None
    _allgather_coordinator = None
    _allgather_cross_node = False
    if not ENABLED:
        return

    world_size = (
        torch.distributed.get_world_size(group=tp_group) if tp_group is not None else 1
    )
    if world_size <= 1:
        # Degenerate sharing group. On a single-rank job that is simply nothing
        # to share, but on a multi-rank job it means the caller picked a group
        # that this topology collapsed (e.g. DSA CP shrinks attn_tp to
        # tp/(dp*attn_cp) == 1) -- fail instead of silently falling back to a
        # private pool per rank, which only surfaces much later as a host
        # memory budget error.
        if (
            torch.distributed.is_available()
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        ):
            raise RuntimeError(
                "HICACHE_SHARED_HOST_KV is enabled but the sharing group has "
                "world_size=1 on a multi-rank job, so no host buffer can be "
                "shared. Check the parallel topology that selected the group."
            )
        return

    _global_members = _safe_group_ranks(tp_group)
    if not _same_node(tp_group):
        local_rank, local_group, local_members = _split_group_by_node(tp_group)
        _tp_rank = local_rank
        _tp_group = local_group
        _node_split = True
        _local_members = local_members
    else:
        _local_members = list(_global_members)

    local_ok = os.path.isdir(SHARED_DIR) and os.access(SHARED_DIR, os.W_OK)
    local_ok = local_ok and callable(getattr(torch.cuda, "cudart", None))
    if not _same_node(_tp_group):
        local_ok = False
    if not _all_true(local_ok):
        raise RuntimeError(
            "HICACHE_SHARED_HOST_KV requires a writable shared directory, "
            "a same-node sharing group, and torch.cuda.cudart host registration support"
        )

    seed = random.SystemRandom().getrandbits(62) if _tp_rank == 0 else 0
    tag = torch.tensor([seed], dtype=torch.int64)
    torch.distributed.all_reduce(
        tag, op=torch.distributed.ReduceOp.MAX, group=_tp_group
    )
    _tag = f"sgl_hicache_{int(tag.item()):016x}"
    _active = True
    use_cross_node_ag = (
        _node_split
        and _global_group is not None
        and h2d_allgather_cross_node_enabled()
    )
    ag_source_group = _global_group if use_cross_node_ag else _tp_group
    _allgather_coordinator, _allgather_group = _build_allgather_group(ag_source_group)
    _allgather_cross_node = bool(use_cross_node_ag and _allgather_group is not None)

    try:
        my_global_rank = (
            torch.distributed.get_rank()
            if torch.distributed.is_initialized()
            else _global_rank
        )
    except Exception:
        my_global_rank = _global_rank

    role_tags = []
    if is_leader():
        role_tags.append("local_shm_leader")
    else:
        role_tags.append("local_shm_follower")
    if is_global_leader():
        role_tags.append("l3_backup_leader")

    topo_part = f" parallel=[{parallel_summary}]" if parallel_summary else ""
    logger.info(
        "HiCache L2 shared host KV configured: node=%s global_rank=%d "
        "roles=%s source=%s split=%s replicated_group=%s(size=%d,rank=%d) "
        "local_shm_group=%s(size=%d,rank=%d) shm_dir=%s tag=%s numa=interleave "
        "verify=%s policy=[%s]%s",
        _node_name(),
        my_global_rank,
        "+".join(role_tags),
        _group_source,
        "node_local" if _node_split else "none",
        _global_members or "n/a",
        len(_global_members) if _global_members else world_size,
        _global_rank,
        _local_members or "n/a",
        group_size(),
        _tp_rank,
        SHARED_DIR,
        _tag,
        "on" if VERIFY else "off",
        _hicache_parallel_policy_summary(),
        topo_part,
    )


def ensure_configured(kvcache=None) -> None:
    """Configure sharing lazily from the live parallel context.

    Normally ``shared_host_kv_hooks`` configures sharing before
    ``auto_size_hicache`` / ``UnifiedRadixCache.__init__`` so the host memory
    budget already reflects ``group_size()``. This lazy entry point remains as
    a safety net for callers that build host pools directly (e.g. GLM-5.x
    ``HostPoolGroup`` outside the DSV4 assembler).

    Rank-partitioned topologies (``layer_shard_enabled``, ``dcp_size > 1``) and
    Decode HiSparse (``enable_hisparse``) are explicitly skipped to prevent
    cross-rank ``/dev/shm`` corruption or interference with HiSparse arenas.
    """
    if _configured or not ENABLED:
        return
    from sglang.srt.runtime_context import get_memory, get_parallel

    parallel = get_parallel()
    try:
        memory = get_memory()
    except Exception:
        memory = None

    reason = _skip_reason(parallel, memory, kvcache)
    if reason is not None:
        disable(reason)
        return

    if kvcache is not None:
        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool

        if not (
            "DeepSeekV4" in type(kvcache).__name__
            or isinstance(kvcache, MLATokenToKVPool)
        ):
            disable(
                f"kvcache {type(kvcache).__name__} is not replicated across the sharing group"
            )
            return

    dp_attn = bool(
        getattr(parallel, "enable_dp_attention", False)
        or getattr(parallel, "attn_dp_size", 1) > 1
    )
    candidates = [
        ("attn_cp_group", getattr(parallel, "attn_cp_group", None)),
        ("attn_tp_group", getattr(parallel, "attn_tp_group", None)),
    ]
    # Under DP attention, ``parallel.tp_group`` spans multiple DP groups with
    # disjoint requests/KV; only include it when attention DP is off.
    if not dp_attn:
        candidates.append(("tp_group", getattr(parallel, "tp_group", None)))

    # sglang hands back GroupCoordinator wrappers; the collectives inside
    # configure() need the raw CPU (Gloo) process group.
    best, best_name, best_size = None, "tp_group", 0
    for name, group in candidates:
        if group is None:
            continue
        size = getattr(group, "world_size", None)
        if size is None:
            size = torch.distributed.get_world_size(group=group)
        if size > best_size:
            best, best_name, best_size = group, name, size
    raw = getattr(best, "cpu_group", None) or best
    raw = getattr(raw, "device_group", None) or raw
    rank = torch.distributed.get_rank(group=raw) if raw is not None else 0
    configure(
        rank,
        raw,
        group_source=best_name,
        parallel_summary=_format_parallel_summary(parallel),
    )


def maybe_shared_alloc(dims, dtype, device: str) -> Optional[torch.Tensor]:
    """Allocate a shared, DMA-registered CPU tensor or return ``None``."""
    if not _active and not _configured and device == "cpu":
        ensure_configured()
    if not _active or device != "cpu":
        return None

    global _allocation_id
    _allocation_id += 1
    number = 1
    for dim in dims:
        number *= int(dim)
    nbytes = number * torch.empty((), dtype=dtype).element_size()
    span = (
        (nbytes + _HUGE_PAGE_SIZE - 1) // _HUGE_PAGE_SIZE
    ) * _HUGE_PAGE_SIZE
    signature = f"{_tag}:{_allocation_id}:{tuple(dims)}:{dtype}"
    suffix = hashlib.sha1(signature.encode()).hexdigest()[:12]
    path = os.path.join(SHARED_DIR, f"{_tag}_{_allocation_id}_{suffix}")

    fd = -1
    mapping = None
    tensor = None
    span_tensor = None
    buffer = None
    local_ok = True
    if _tp_rank == 0:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            os.ftruncate(fd, span)
        except Exception:
            local_ok = False
            logger.exception("Failed to create shared host KV file %s", path)
    _barrier()

    if local_ok:
        try:
            if _tp_rank != 0:
                fd = os.open(path, os.O_RDWR)
            mapping = mmap.mmap(
                fd,
                span,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
        except Exception:
            local_ok = False
            logger.exception("Failed to map shared host KV file %s", path)
        finally:
            if fd >= 0:
                os.close(fd)
                fd = -1
    _barrier()

    if _tp_rank == 0:
        try:
            os.unlink(path)
        except OSError:
            pass

    if local_ok and mapping is not None:
        saved_policy = _set_mempolicy_interleave()
        try:
            _advise_hugepage(mapping, span)
            buffer = (ctypes.c_char * nbytes).from_buffer(mapping)
            tensor = torch.frombuffer(buffer, dtype=dtype, count=number).view(*dims)
            # The mapping is padded to a 2 MiB multiple, but ``tensor`` only
            # covers the logical bytes. Keep a byte view over the whole span so
            # DMA registration can use a 2 MiB-aligned length (see
            # ``registration_tensor``).
            span_buffer = (ctypes.c_char * span).from_buffer(mapping)
            span_tensor = torch.frombuffer(
                span_buffer, dtype=torch.uint8, count=span
            )
            _host_register(tensor)
        except Exception:
            local_ok = False
            logger.exception(
                "Failed to register shared host KV allocation %s", path
            )
        finally:
            _restore_mempolicy(saved_policy)

    if fd >= 0:
        os.close(fd)

    if not _all_true(local_ok):
        if tensor is not None:
            _host_unregister(tensor)
            tensor = None
        span_tensor = None
        buffer = None
        if mapping is not None:
            try:
                mapping.close()
            except BufferError:
                logger.debug(
                    "Shared host KV mapping still has exported views after "
                    "allocation failure"
                )
        raise RuntimeError(
            "Shared host KV allocation failed on at least one rank"
        )

    assert tensor is not None and mapping is not None
    _mappings.append(
        _Mapping(
            tensor,
            mapping,
            True,
            base=tensor.data_ptr(),
            span=span,
            span_tensor=span_tensor,
        )
    )
    if _tp_rank == 0:
        logger.info(
            "HiCache L2 shm allocated: alloc_id=%d role=creator(local_leader) "
            "node=%s local_shm_group=%s path=%s dims=%s dtype=%s "
            "logical=%s mapped_span=%s ptr=%#x",
            _allocation_id,
            _node_name(),
            _local_members or f"size={group_size()}",
            path,
            tuple(int(d) for d in dims),
            dtype,
            _format_bytes(nbytes),
            _format_bytes(span),
            tensor.data_ptr(),
        )
    else:
        logger.debug(
            "HiCache L2 shm mapped: alloc_id=%d role=mapper(local_rank=%d) "
            "node=%s path=%s dims=%s dtype=%s logical=%s mapped_span=%s ptr=%#x",
            _allocation_id,
            _tp_rank,
            _node_name(),
            path,
            tuple(int(d) for d in dims),
            dtype,
            _format_bytes(nbytes),
            _format_bytes(span),
            tensor.data_ptr(),
        )
    return tensor


def registration_tensor(tensor: torch.Tensor) -> Optional[torch.Tensor]:
    """Return a 2 MiB-aligned byte view covering ``tensor``, or ``None``.

    An L3 backend registers a host buffer for DMA with the tensor's *logical*
    byte count, but SPDK's ``spdk_mem_register`` only accepts a range that is
    2 MiB-aligned and whose length is a multiple of 2 MiB. Shared allocations
    already round the mmap length up to a 2 MiB multiple, so the padded tail is
    mapped memory this process owns; handing the backend the full span makes
    the length legal without moving any data. Returns ``None`` when the tensor
    is not shared, or when the mapping is not 2 MiB-aligned (then the caller
    keeps the exact-size registration).
    """
    if not _active:
        return None
    ptr = tensor.data_ptr()
    end = ptr + tensor.numel() * tensor.element_size()
    for record in _mappings:
        if not (record.base <= ptr and end <= record.base + record.span):
            continue
        if record.span_tensor is None:
            return None
        if record.base % _HUGE_PAGE_SIZE or record.span % _HUGE_PAGE_SIZE:
            logger.warning(
                "Shared host KV mapping at %#x (span=%d) is not 2 MiB-aligned; "
                "registering the exact buffer length instead",
                record.base,
                record.span,
            )
            return None
        return record.span_tensor
    return None


def shared_alloc_or_default(
    dims, *, dtype, device, pin_memory, allocator
) -> torch.Tensor:
    """Return a shared host tensor, or fall back to upstream host allocation."""
    shared = maybe_shared_alloc(dims, dtype, device)
    if shared is not None:
        return shared
    from sglang.srt.mem_cache.pool_host.common import alloc_with_host_register

    return alloc_with_host_register(
        dims,
        dtype=dtype,
        device=device,
        pin_memory=pin_memory,
        allocator=allocator,
    )


def allgather_group():
    """Dedicated process group for the sharded H2D load, or ``None``.

    The load runs on the cache controller's own thread and stream, so it must
    not share a communicator with the main thread's collectives. The group is
    built once, collectively over the whole job, in ``configure``, and only
    when ``HICACHE_H2D_ALLGATHER`` asks for it -- nothing else needs it. Use
    ``group_size`` / ``group_rank`` for the sharing group's shape; those do not
    depend on this.
    """
    return _allgather_group


def allgather_coordinator():
    """Dedicated ``GroupCoordinator`` for the sharded H2D load, or ``None``.

    Prefer this over ``allgather_group()`` so ``all_gather_into_tensor`` routes
    through Kunlun's XPU communicator / custom op registration and supports
    symmetric-memory workspace allocation.
    """
    return _allgather_coordinator


def _group_tiling(members: list[int], world: int) -> Optional[list[list[int]]]:
    """Every sharing group in the job, derived from this rank's membership alone.

    ``new_group`` / ``init_model_parallel_group`` must be called by all ranks
    with the same sequence of rank lists. A 2D parallel topology (DP x CP x TP)
    lays its groups out as strided arithmetic progressions inside
    ``span = size * step`` blocks, matching
    ``parallel_state._init_attn_cp_overlap_group``. Returns ``None`` when
    ``members`` is not a progression that uniformly tiles ``0 .. world - 1``.
    """
    size = len(members)
    if size <= 0 or world <= 0 or world % size != 0:
        return None
    if members[0] < 0 or members[-1] >= world:
        return None
    if size == 1:
        return [[rank] for rank in range(world)]
    step = members[1] - members[0]
    if step <= 0 or any(b - a != step for a, b in zip(members, members[1:])):
        return None
    span = size * step
    if world % span != 0:
        return None
    tiling = [
        [base + i + k * step for k in range(size)]
        for base in range(0, world, span)
        for i in range(step)
    ]
    return tiling if members in tiling else None


def _warmup_allgather_group(
    device_group, group_size_n: int, local_rank: Optional[int] = None
) -> None:
    """Eagerly initialize the XCCL/BKCL communicator during startup.

    XCCL/BKCL allocates its ring buffers lazily on the first collective using
    raw driver memory outside PyTorch's caching allocator. Warming up with a
    tiny 16-byte all-gather directly on ``device_group`` during startup
    reserves those ring buffers while driver HBM is plentiful, preventing
    mid-run OOM when PyTorch's caching allocator has filled device memory, and
    removes the first-hit spike.
    """
    if group_size_n <= 1 or device_group is None or not torch.cuda.is_available():
        return
    dev_idx = (
        local_rank if local_rank is not None else torch.cuda.current_device()
    )
    device = torch.device("cuda", dev_idx)
    send_buf = torch.zeros(16, dtype=torch.uint8).to(device)
    recv_buf = torch.empty(16 * group_size_n, dtype=torch.uint8).to(device)
    torch.distributed.all_gather_into_tensor(
        recv_buf, send_buf, group=device_group
    )
    torch.cuda.synchronize(device)
    logger.info(
        "HiCache L2 allgather communicator eagerly warmed up "
        "(group=hicache_l2_ag, size=%d, device=%s)",
        group_size_n,
        device,
    )


def _build_allgather_group(group):
    """Duplicate ``group`` into a private communicator on every rank.

    The load runs on the cache controller's thread and streams, so it needs a
    communicator the main thread never touches.

    CONTRACT: ``init_model_parallel_group`` / ``new_group`` is collective over
    the *default* group, so every rank in the job must reach ``configure``, the
    same number of times, in the same order. ``configure`` is driven from the
    host pool build path, which is symmetric across ranks today -- do not put a
    per-rank or per-role condition in front of it, or startup hangs here with
    nothing in the log to explain it. The group is only built when
    ``HICACHE_H2D_ALLGATHER`` is set, so the plain shared-host-KV path does not
    take on this hazard.
    """
    if group is None or not torch.distributed.is_initialized():
        return None, None
    if not get_bool_env_var("HICACHE_H2D_ALLGATHER", "false"):
        return None, None
    world = torch.distributed.get_world_size()
    members = sorted(torch.distributed.get_process_group_ranks(group))
    me = torch.distributed.get_rank()
    tiling = _group_tiling(members, world)
    if tiling is None or members not in tiling:
        raise RuntimeError(
            "HICACHE_H2D_ALLGATHER cannot derive the job's sharing-group "
            f"layout from this rank's members {members} (world={world}). The "
            "sharded H2D needs a private communicator per sharing group and "
            "will not guess at a non-uniform topology."
        )
    try:
        from sglang.srt.distributed import parallel_state
    except ImportError:
        parallel_state = None

    world_group = (
        getattr(parallel_state, "_WORLD", None) if parallel_state is not None else None
    )
    if world_group is not None and getattr(world_group, "device_group", None) is not None:
        backend = torch.distributed.get_backend(world_group.device_group)
        # SGLang 0.5.23 renamed ``use_mscclpp_allreduce`` -> ``use_mscclpp``.
        coordinator = parallel_state.init_model_parallel_group(
            tiling,
            world_group.local_rank,
            backend,
            use_custom_allreduce=False,
            use_mscclpp=False,
            use_torch_symm_mem_allreduce=False,
            use_message_queue_broadcaster=False,
            group_name="hicache_l2_ag",
        )
        _warmup_allgather_group(
            coordinator.device_group, len(members), world_group.local_rank
        )
        return coordinator, coordinator.device_group

    mine = None
    for ranks in tiling:
        created = torch.distributed.new_group(ranks=ranks)
        if me in ranks:
            mine = created
    _warmup_allgather_group(mine, len(members))
    return None, mine


def _indices_digest(host_indices) -> int:
    return int(
        hashlib.sha1(host_indices.detach().cpu().contiguous().numpy().tobytes())
        .hexdigest()[:15],
        16,
    )


def _verify_group():
    return _global_group if _global_group is not None else _tp_group


def verify_indices(host_indices) -> None:
    """Fail collectively if replicated ranks disagree on shared host slots."""
    group = _verify_group()
    if not (_active and VERIFY and group is not None):
        return
    value = torch.tensor([_indices_digest(host_indices)], dtype=torch.int64)
    minimum, maximum = value.clone(), value.clone()
    torch.distributed.all_reduce(
        minimum, op=torch.distributed.ReduceOp.MIN, group=group
    )
    torch.distributed.all_reduce(
        maximum, op=torch.distributed.ReduceOp.MAX, group=group
    )
    if int(minimum.item()) != int(maximum.item()):
        raise RuntimeError("TP ranks allocated different shared host KV slots")


def verify_accumulate(host_indices) -> None:
    """Fold one prefetch allocation into the pending agreement digest.

    Prefetch landing pages are allocated per rank and only stay in agreement
    because every rank runs the same alloc/free sequence. Checking each
    allocation with its own collective is not safe here: these calls happen in
    the admission loop, whose per-request order is not guaranteed to match
    across ranks, and mismatched collectives would hang. XOR is
    order-independent, so the digests are accumulated locally and compared once
    per scheduling pass by ``verify_flush``.
    """
    global _verify_count, _verify_digest
    if not (_active and VERIFY) or host_indices is None:
        return
    if host_indices.numel() == 0:
        return
    _verify_digest ^= _indices_digest(host_indices)
    _verify_count += 1


def verify_flush() -> None:
    """Compare this pass's accumulated prefetch allocations across the group.

    A count mismatch means the ranks simply looked at a different number of
    prefetches in this pass (window skew), which is benign and resolves itself
    once both sides reset. Equal counts with different digests is the real
    failure: the ranks staged the same number of fetches into *different*
    shared pages, which silently corrupts KV.
    """
    global _verify_count, _verify_digest
    group = _verify_group()
    if not (_active and VERIFY and group is not None):
        return
    count, digest = _verify_count, _verify_digest
    _verify_count, _verify_digest = 0, 0
    value = torch.tensor([count, digest], dtype=torch.int64)
    minimum, maximum = value.clone(), value.clone()
    torch.distributed.all_reduce(
        minimum, op=torch.distributed.ReduceOp.MIN, group=group
    )
    torch.distributed.all_reduce(
        maximum, op=torch.distributed.ReduceOp.MAX, group=group
    )
    if int(minimum[0].item()) != int(maximum[0].item()):
        logger.warning(
            "Shared host KV verification window skew: ranks checked %d..%d "
            "prefetches this pass; skipping the digest comparison",
            int(minimum[0].item()),
            int(maximum[0].item()),
        )
        return
    if int(minimum[1].item()) != int(maximum[1].item()):
        raise RuntimeError(
            "TP ranks staged prefetches into different shared host KV slots "
            f"({count} prefetches this pass); shared host KV requires every "
            "rank to allocate identical host indices"
        )


def shutdown() -> None:
    """Release all shared mappings; safe to call more than once."""
    while _mappings:
        mapping = _mappings.pop()
        if mapping.registered and mapping.tensor is not None:
            _host_unregister(mapping.tensor)
        mapping.tensor = None
        mapping.span_tensor = None
        try:
            mapping.mapping.close()
        except (BufferError, OSError):
            logger.debug("Failed to close shared host KV mapping", exc_info=True)


atexit.register(shutdown)
