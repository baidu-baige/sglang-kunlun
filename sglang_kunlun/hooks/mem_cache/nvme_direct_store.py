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
"""Direct-I/O NVMe Slot-Arena L3 storage backend for SGLang HiCache on Kunlun.

Replaces per-page small-file buffered I/O with a pre-allocated circular block
arena (``arena.bin``) opened once with ``O_DIRECT`` and a shared-memory
``mmap`` open-addressing index (``index.shm``):

1. Zero per-page file creation/rename/stat syscalls (eliminates ext4 dentry
   and inode lock contention across multi-pool models such as DeepSeek-V4.1).
2. 100% ``O_DIRECT`` bypass of the Linux OS Page Cache even for non-4KB-aligned
   sub-pools (e.g., 154,624 B / 33,792 B / 77,312 B / 16,896 B) by padding each
   slot to a 4096-byte boundary using thread-local reusable ``mmap`` bounce
   buffers and ``os.pwritev`` / ``os.preadv``.
3. Parallel write and read thread pools (fixing upstream single-threaded
   sequential writes in ``HiCacheFastFile._transfer_pages``).
4. Cross-rank MLA/CP namespace sharing: normalizes ``attn_cp_rank`` to 0 when
   ``is_mla_model=True`` so TP0 writes once and TP0..TP(N-1) observe all pages
   in O(1) via the seqlock-protected shared-memory index; when
   ``HICACHE_SHARED_HOST_KV=1`` is active, non-owner MLA ranks skip redundant
   NVMe reads into the shared host pool.
"""

from __future__ import annotations

import copy
import ctypes
import errno
import fcntl
import hashlib
import logging
import mmap
import os
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, List, Optional

logger = logging.getLogger(__name__)

_DIRECT_ALIGN = 4096
_O_DIRECT = getattr(os, "O_DIRECT", 0)
_HAS_PREADV = hasattr(os, "preadv") and hasattr(os, "pwritev")

_DEFAULT_ARENA_CAPACITY = 200 * 1024 * 1024 * 1024  # 200 GiB
_DEFAULT_INDEX_BUCKETS = 1 << 19  # 524,288 buckets (~20 MiB mmap)
_DEFAULT_WRITE_WORKERS = 16
_DEFAULT_READ_WORKERS = 16
_ZERO_PAD = bytes(_DIRECT_ALIGN)

_INDEX_MAGIC = b"KLNVME01"
_INDEX_VERSION = 1
_HEADER_STRUCT = struct.Struct("<8sIIQQQ24x")
_HEADER_SIZE = _HEADER_STRUCT.size  # 64 bytes
# key_lo, key_hi, logical_offset, seq, exact_bytes, aligned_bytes
_BUCKET_STRUCT = struct.Struct("<QQQQII")
_BUCKET_SIZE = _BUCKET_STRUCT.size  # 40 bytes
_SEQ_OFFSET_IN_BUCKET = 24
_CURSOR_OFFSET_IN_HEADER = 24
_MAX_PROBE = 64


def _align_up(size: int, alignment: int = _DIRECT_ALIGN) -> int:
    return ((size + alignment - 1) // alignment) * alignment


def _align_down(size: int, alignment: int = _DIRECT_ALIGN) -> int:
    return (size // alignment) * alignment


def _buffer_is_direct_aligned(buffers: list[memoryview], total_bytes: int) -> bool:
    """Return True if a single buffer is 4KB-aligned in both address and length."""
    if (
        len(buffers) != 1
        or total_bytes == 0
        or (total_bytes & (_DIRECT_ALIGN - 1)) != 0
    ):
        return False
    try:
        addr = ctypes.addressof(ctypes.c_char.from_buffer(buffers[0]))
    except (TypeError, ValueError):
        return False
    return (addr & (_DIRECT_ALIGN - 1)) == 0


def _hash_key_128(key: str) -> tuple[int, int]:
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=16).digest()
    return struct.unpack("<QQ", digest)


def _parse_capacity_bytes(raw: Any, default: int = _DEFAULT_ARENA_CAPACITY) -> int:
    if raw is None:
        return default
    if isinstance(raw, (int, float)):
        val = int(raw)
        return max(_DIRECT_ALIGN * 4, _align_down(val))
    text = str(raw).strip().upper()
    if not text:
        return default
    units = (
        ("TIB", 1024**4),
        ("GIB", 1024**3),
        ("MIB", 1024**2),
        ("KIB", 1024),
        ("TB", 1000**4),
        ("GB", 1000**3),
        ("MB", 1000**2),
        ("KB", 1000),
        ("B", 1),
    )
    for suffix, mult in units:
        if text.endswith(suffix):
            num = float(text[: -len(suffix)].strip())
            return max(_DIRECT_ALIGN * 4, _align_down(int(num * mult)))
    return max(_DIRECT_ALIGN * 4, _align_down(int(float(text))))


class _DirectSlotArena:
    """Pre-allocated circular O_DIRECT block arena with mmap shared index."""

    def __init__(
        self,
        namespace_dir: str,
        *,
        capacity_bytes: int = _DEFAULT_ARENA_CAPACITY,
        num_buckets: int = _DEFAULT_INDEX_BUCKETS,
        is_writer: bool = True,
        use_direct: bool = True,
    ) -> None:
        self.namespace_dir = namespace_dir
        self.is_writer = is_writer
        self._want_direct = bool(use_direct and _O_DIRECT != 0 and _HAS_PREADV)
        self._direct_enabled = False
        self._closed = False

        # Round num_buckets up to a power of two >= 256.
        nb = 256
        while nb < max(256, int(num_buckets)):
            nb <<= 1
        self._num_buckets = nb
        self._bucket_mask = nb - 1
        self._capacity_bytes = max(_DIRECT_ALIGN * 4, _align_down(int(capacity_bytes)))
        self._safety_margin = min(self._capacity_bytes // 8, 64 * 1024 * 1024)
        self._safe_cap = max(_DIRECT_ALIGN, self._capacity_bytes - self._safety_margin)

        self._write_lock = threading.Lock()
        self._io_fallback_lock = threading.Lock()
        self._inflight_writes: set[str] = set()
        self._tls = threading.local()
        self._all_bounces: list[mmap.mmap] = []
        self._bounces_lock = threading.Lock()

        os.makedirs(self.namespace_dir, exist_ok=True)
        self._arena_path = os.path.join(self.namespace_dir, "arena.bin")
        self._index_path = os.path.join(self.namespace_dir, "index.shm")
        self._lock_path = os.path.join(self.namespace_dir, "arena.lock")

        self._arena_fd = -1
        self._index_fd = -1
        self._index_mm: Optional[mmap.mmap] = None
        self._index_view: Optional[memoryview] = None
        self._init_files()

    def _init_files(self) -> None:
        table_bytes = _HEADER_SIZE + self._num_buckets * _BUCKET_SIZE
        lock_fd = os.open(self._lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            self._index_fd = os.open(self._index_path, os.O_RDWR | os.O_CREAT, 0o600)
            st = os.fstat(self._index_fd)
            need_init = st.st_size < table_bytes
            if not need_init:
                hdr = os.pread(self._index_fd, _HEADER_SIZE, 0)
                magic, ver, nb, cap, _, _ = _HEADER_STRUCT.unpack(hdr)
                if magic != _INDEX_MAGIC or ver != _INDEX_VERSION:
                    need_init = True
                else:
                    # Adopt existing shared index geometry.
                    self._num_buckets = nb
                    self._bucket_mask = nb - 1
                    self._capacity_bytes = cap
                    self._safety_margin = min(cap // 8, 64 * 1024 * 1024)
                    self._safe_cap = max(_DIRECT_ALIGN, cap - self._safety_margin)
                    table_bytes = _HEADER_SIZE + nb * _BUCKET_SIZE

            if need_init:
                os.ftruncate(self._index_fd, 0)
                os.ftruncate(self._index_fd, table_bytes)
                hdr = _HEADER_STRUCT.pack(
                    _INDEX_MAGIC,
                    _INDEX_VERSION,
                    self._num_buckets,
                    self._capacity_bytes,
                    0,
                    0,
                )
                os.pwrite(self._index_fd, hdr, 0)

            prot = mmap.PROT_READ | (mmap.PROT_WRITE if self.is_writer else 0)
            self._index_mm = mmap.mmap(
                self._index_fd, table_bytes, mmap.MAP_SHARED, prot
            )
            self._index_view = memoryview(self._index_mm)

            base_flags = (
                os.O_RDWR | os.O_CREAT if self.is_writer else os.O_RDONLY | os.O_CREAT
            )
            if self._want_direct:
                try:
                    self._arena_fd = os.open(
                        self._arena_path, base_flags | _O_DIRECT, 0o600
                    )
                    self._direct_enabled = True
                except OSError:
                    self._arena_fd = os.open(self._arena_path, base_flags, 0o600)
                    self._direct_enabled = False
            else:
                self._arena_fd = os.open(self._arena_path, base_flags, 0o600)
                self._direct_enabled = False

            arena_st = os.fstat(self._arena_fd)
            if arena_st.st_size < self._capacity_bytes and self.is_writer:
                os.ftruncate(self._arena_fd, self._capacity_bytes)
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)

    @property
    def direct_enabled(self) -> bool:
        """Return whether the arena was opened with O_DIRECT."""
        return self._direct_enabled

    def _read_cursor(self) -> int:
        return struct.unpack_from("<Q", self._index_view, _CURSOR_OFFSET_IN_HEADER)[0]

    def _write_cursor_val(self, val: int) -> None:
        struct.pack_into("<Q", self._index_view, _CURSOR_OFFSET_IN_HEADER, val)

    def _get_bounce(self, size: int) -> tuple[mmap.mmap, memoryview]:
        buf: Optional[mmap.mmap] = getattr(self._tls, "bounce", None)
        view: Optional[memoryview] = getattr(self._tls, "bounce_view", None)
        if buf is None or len(buf) < size:
            alloc_size = _align_up(max(size, 256 * 1024))
            if view is not None:
                view.release()
            if buf is not None:
                buf.close()
                with self._bounces_lock:
                    try:
                        self._all_bounces.remove(buf)
                    except ValueError:
                        pass
            buf = mmap.mmap(-1, alloc_size)
            view = memoryview(buf)
            self._tls.bounce = buf
            self._tls.bounce_view = view
            with self._bounces_lock:
                self._all_bounces.append(buf)
        return buf, view

    def _pwrite_exact(self, offset: int, view: memoryview, length: int) -> None:
        done = 0
        while done < length:
            sub = view[done:length]
            if _HAS_PREADV:
                try:
                    n = os.pwritev(self._arena_fd, [sub], offset + done)
                except OSError as exc:
                    if exc.errno == errno.EINTR:
                        continue
                    raise
            else:
                with self._io_fallback_lock:
                    os.lseek(self._arena_fd, offset + done, os.SEEK_SET)
                    n = os.write(self._arena_fd, sub)
            if n <= 0:
                raise OSError("short pwrite to NVMe arena")
            done += n

    def _pread_exact(self, offset: int, view: memoryview, length: int) -> None:
        done = 0
        while done < length:
            sub = view[done:length]
            if _HAS_PREADV:
                try:
                    n = os.preadv(self._arena_fd, [sub], offset + done)
                except OSError as exc:
                    if exc.errno == errno.EINTR:
                        continue
                    raise
            else:
                with self._io_fallback_lock:
                    os.lseek(self._arena_fd, offset + done, os.SEEK_SET)
                    data = os.read(self._arena_fd, length - done)
                    n = len(data)
                    if n > 0:
                        sub[:n] = data
            if n <= 0:
                raise OSError("short pread from NVMe arena")
            done += n

    def _lookup(
        self, key_lo: int, key_hi: int
    ) -> Optional[tuple[int, int, int, int, int]]:
        """Return (bucket_idx, logical_offset, seq, exact_bytes, aligned_bytes) or None."""
        view = self._index_view
        if view is None or self._closed:
            return None
        cursor = self._read_cursor()
        mask = self._bucket_mask
        safe_cap = self._safe_cap
        start = key_lo & mask
        for step in range(_MAX_PROBE):
            idx = (start + step) & mask
            off = _HEADER_SIZE + idx * _BUCKET_SIZE
            klo, khi, loff, seq, ebytes, abytes = _BUCKET_STRUCT.unpack_from(view, off)
            if seq == 0:
                return None
            if (seq & 1) == 0 and klo == key_lo and khi == key_hi:
                if cursor >= loff and (cursor - loff) <= safe_cap:
                    return idx, loff, seq, ebytes, abytes
                return None
        return None

    def contains(self, key: str) -> bool:
        """Return whether ``key`` has a published entry in the shared index."""
        klo, khi = _hash_key_128(key)
        return self._lookup(klo, khi) is not None

    def read(self, key: str, buffers: list[memoryview]) -> bool:
        """Read the stored page for ``key`` into ``buffers`` if still valid."""
        expected = sum(len(b) for b in buffers)
        klo, khi = _hash_key_128(key)
        hit = self._lookup(klo, khi)
        if hit is None:
            return False
        idx, loff, seq1, ebytes, abytes = hit
        if ebytes != expected:
            return False
        if abytes == 0:
            return True

        phys_offset = loff % self._capacity_bytes
        zero_copy = (abytes == ebytes) and _buffer_is_direct_aligned(buffers, ebytes)
        if zero_copy:
            target_view = buffers[0]
        else:
            _, target_view = self._get_bounce(abytes)
        try:
            self._pread_exact(phys_offset, target_view, abytes)
        except OSError as exc:
            logger.warning("NVMe arena pread failed for %s: %s", key, exc)
            return False

        # Seqlock re-validation: ensure slot was not overwritten during pread.
        off = _HEADER_SIZE + idx * _BUCKET_SIZE
        seq2 = struct.unpack_from("<Q", self._index_view, off + _SEQ_OFFSET_IN_BUCKET)[
            0
        ]
        cursor = self._read_cursor()
        if seq2 != seq1 or cursor < loff or (cursor - loff) > self._safe_cap:
            return False

        if not zero_copy:
            pos = 0
            for mv in buffers:
                sz = len(mv)
                mv[:] = target_view[pos : pos + sz]
                pos += sz
        return True

    def write(self, key: str, buffers: list[memoryview]) -> tuple[bool, int]:
        """Append ``buffers`` to the arena and publish the updated index entry."""
        if not self.is_writer or self._closed:
            return False, 0
        ebytes = sum(len(b) for b in buffers)
        klo, khi = _hash_key_128(key)
        if ebytes == 0:
            # Zero-byte placeholder pools (e.g. DeepSeek-V4.1 primary PoolName.KV)
            # must still be published in index.shm so batch_exists_v2 sees them.
            with self._write_lock:
                existing = self._lookup(klo, khi)
                if existing is not None and existing[3] == 0:
                    return True, 0
                cursor = self._read_cursor()
                self._publish_bucket_locked(klo, khi, cursor, 0, 0)
            return True, 0
        abytes = _align_up(ebytes)
        if abytes > self._safe_cap:
            logger.warning(
                "NVMe arena page %d B exceeds safe capacity %d B; skipping %s",
                abytes,
                self._safe_cap,
                key,
            )
            return False, 0

        with self._write_lock:
            existing = self._lookup(klo, khi)
            if existing is not None and existing[3] == ebytes:
                return True, 0
            if key in self._inflight_writes:
                return True, 0
            self._inflight_writes.add(key)

            cursor = self._read_cursor()
            phys = cursor % self._capacity_bytes
            if phys + abytes > self._capacity_bytes:
                # Skip end-of-file remainder so no page splits across EOF.
                cursor += self._capacity_bytes - phys
                phys = 0
            loff = cursor
            self._write_cursor_val(cursor + abytes)

        try:
            if (abytes == ebytes) and _buffer_is_direct_aligned(buffers, ebytes):
                self._pwrite_exact(phys, buffers[0], abytes)
            else:
                _, bview = self._get_bounce(abytes)
                pos = 0
                for mv in buffers:
                    sz = len(mv)
                    bview[pos : pos + sz] = mv
                    pos += sz
                if abytes > ebytes:
                    bview[ebytes:abytes] = _ZERO_PAD[: abytes - ebytes]
                self._pwrite_exact(phys, bview, abytes)
        except OSError as exc:
            logger.warning("NVMe arena pwrite failed for %s: %s", key, exc)
            with self._write_lock:
                self._inflight_writes.discard(key)
            return False, 0

        with self._write_lock:
            self._inflight_writes.discard(key)
            self._publish_bucket_locked(klo, khi, loff, ebytes, abytes)
        return True, ebytes

    def _publish_bucket_locked(
        self, key_lo: int, key_hi: int, loff: int, ebytes: int, abytes: int
    ) -> None:
        view = self._index_view
        cursor = self._read_cursor()
        mask = self._bucket_mask
        safe_cap = self._safe_cap
        start = key_lo & mask

        target_idx = -1
        target_seq = 0
        oldest_idx = start
        oldest_loff = 1 << 63
        oldest_seq = 0

        for step in range(_MAX_PROBE):
            idx = (start + step) & mask
            off = _HEADER_SIZE + idx * _BUCKET_SIZE
            klo, khi, cur_loff, seq, _, _ = _BUCKET_STRUCT.unpack_from(view, off)
            if seq == 0:
                target_idx = idx
                target_seq = 0
                break
            if klo == key_lo and khi == key_hi:
                target_idx = idx
                target_seq = seq
                break
            if cursor >= cur_loff and (cursor - cur_loff) > safe_cap:
                target_idx = idx
                target_seq = seq
                break
            if cur_loff < oldest_loff:
                oldest_loff = cur_loff
                oldest_idx = idx
                oldest_seq = seq

        if target_idx == -1:
            target_idx = oldest_idx
            target_seq = oldest_seq

        off = _HEADER_SIZE + target_idx * _BUCKET_SIZE
        odd_seq = (target_seq + 1) | 1
        even_seq = odd_seq + 1
        # Seqlock protocol: mark odd -> write payload -> mark even.
        struct.pack_into("<Q", view, off + _SEQ_OFFSET_IN_BUCKET, odd_seq)
        _BUCKET_STRUCT.pack_into(
            view, off, key_lo, key_hi, loff, odd_seq, ebytes, abytes
        )
        struct.pack_into("<Q", view, off + _SEQ_OFFSET_IN_BUCKET, even_seq)

    def clear(self) -> bool:
        """Reset the shared index table and cursor when this arena is a writer."""
        if not self.is_writer or self._closed:
            return True
        with self._write_lock:
            table_size = self._num_buckets * _BUCKET_SIZE
            self._index_view[_HEADER_SIZE : _HEADER_SIZE + table_size] = bytes(
                table_size
            )
            self._write_cursor_val(0)
        return True

    def close(self) -> None:
        """Unmap shared memory and close arena resources."""
        if self._closed:
            return
        self._closed = True
        with self._bounces_lock:
            for buf in self._all_bounces:
                try:
                    buf.close()
                except Exception:
                    pass
            self._all_bounces.clear()
        if self._index_view is not None:
            try:
                self._index_view.release()
            except Exception:
                pass
            self._index_view = None
        if self._index_mm is not None:
            try:
                self._index_mm.close()
            except Exception:
                pass
            self._index_mm = None
        if self._index_fd != -1:
            try:
                os.close(self._index_fd)
            except OSError:
                pass
            self._index_fd = -1
        if self._arena_fd != -1:
            try:
                os.close(self._arena_fd)
            except OSError:
                pass
            self._arena_fd = -1


class _StripedSlotArena:
    """Multi-NVMe striped wrapper sharding keys across N _DirectSlotArena shards."""

    def __init__(
        self,
        namespace_dirs: list[str],
        *,
        capacity_bytes: int = _DEFAULT_ARENA_CAPACITY,
        num_buckets: int = _DEFAULT_INDEX_BUCKETS,
        is_writer: bool = True,
        use_direct: bool = True,
    ) -> None:
        if not namespace_dirs:
            raise ValueError("namespace_dirs must be non-empty")
        n = len(namespace_dirs)
        per_cap = max(_DIRECT_ALIGN * 4, _align_down(capacity_bytes // n))
        per_buckets = max(256, num_buckets // n)
        self._shards = [
            _DirectSlotArena(
                d,
                capacity_bytes=per_cap,
                num_buckets=per_buckets,
                is_writer=is_writer,
                use_direct=use_direct,
            )
            for d in namespace_dirs
        ]
        self._num_shards = n
        self.is_writer = is_writer
        self._capacity_bytes = sum(sh._capacity_bytes for sh in self._shards)

    @property
    def direct_enabled(self) -> bool:
        """Return whether every stripe shard is using O_DIRECT."""
        return all(sh.direct_enabled for sh in self._shards)

    def _shard_for(self, key: str) -> _DirectSlotArena:
        if self._num_shards == 1:
            return self._shards[0]
        klo, _ = _hash_key_128(key)
        return self._shards[klo % self._num_shards]

    def contains(self, key: str) -> bool:
        """Return whether ``key`` exists in its assigned NVMe stripe."""
        return self._shard_for(key).contains(key)

    def read(self, key: str, buffers: list[memoryview]) -> bool:
        """Read ``key`` from its assigned NVMe stripe into ``buffers``."""
        return self._shard_for(key).read(key, buffers)

    def write(self, key: str, buffers: list[memoryview]) -> tuple[bool, int]:
        """Write ``key`` into its assigned NVMe stripe."""
        return self._shard_for(key).write(key, buffers)

    def clear(self) -> bool:
        """Clear all NVMe stripe shards."""
        return all(sh.clear() for sh in self._shards)

    def close(self) -> None:
        """Close all NVMe stripe shards."""
        for sh in self._shards:
            sh.close()


def _make_direct_storage_class():
    from sglang.srt.mem_cache.storage.fast_file.fast_file_store import (
        HiCacheFastFile,
    )

    class KunlunNVMeDirectHiCacheStorage(HiCacheFastFile):
        """Slot-arena O_DIRECT NVMe L3 backend for Kunlun P800."""

        def __init__(
            self,
            storage_config,
            mem_pool_host=None,
            file_path: str = "/tmp/hicache_storage",
        ):
            # Support SGLang dynamic backend loading where 2nd arg may be extra_config dict.
            if isinstance(mem_pool_host, dict):
                mem_pool_host = None
            super().__init__(
                storage_config,
                mem_pool_host=mem_pool_host,
                file_path=file_path,
            )
            extra = storage_config.extra_config or {}
            self._tp_rank = int(getattr(storage_config, "tp_rank", 0) or 0)
            self.write_workers = max(
                1, int(extra.get("write_workers", _DEFAULT_WRITE_WORKERS))
            )
            if (
                "read_workers" not in extra
                and self.read_workers < _DEFAULT_READ_WORKERS
            ):
                self.read_workers = _DEFAULT_READ_WORKERS
                if self._read_executor is not None:
                    self._read_executor.shutdown(wait=False)
                self._read_executor = ThreadPoolExecutor(
                    max_workers=self.read_workers,
                    thread_name_prefix=f"KunlunNVMeRead-{self._tp_rank}",
                )
            self._write_executor: Optional[ThreadPoolExecutor] = None
            if self.write_workers > 1:
                self._write_executor = ThreadPoolExecutor(
                    max_workers=self.write_workers,
                    thread_name_prefix=f"KunlunNVMeWrite-{self._tp_rank}",
                )

            cap_raw = extra.get("max_size", extra.get("max_size_bytes"))
            capacity_bytes = _parse_capacity_bytes(cap_raw, _DEFAULT_ARENA_CAPACITY)
            num_buckets = int(extra.get("index_buckets", _DEFAULT_INDEX_BUCKETS))
            is_writer = (not self._is_rank_replicated) or (self._tp_rank == 0)
            use_direct = bool(extra.get("use_o_direct", True))
            self._dedup_shared_host_reads = bool(
                extra.get("dedup_shared_host_reads", True)
                and self._is_rank_replicated
                and self._tp_rank != 0
                and self._shared_host_kv_enabled()
            )

            raw_paths = extra.get("file_storage_paths")
            if isinstance(raw_paths, (list, tuple)) and len(raw_paths) > 1:
                ns_name = os.path.basename(self.file_path)
                ns_dirs = [os.path.join(str(r), ns_name) for r in raw_paths]
                self._arena = _StripedSlotArena(
                    ns_dirs,
                    capacity_bytes=capacity_bytes,
                    num_buckets=num_buckets,
                    is_writer=is_writer,
                    use_direct=use_direct,
                )
                num_stripes = len(ns_dirs)
            else:
                self._arena = _DirectSlotArena(
                    self.file_path,
                    capacity_bytes=capacity_bytes,
                    num_buckets=num_buckets,
                    is_writer=is_writer,
                    use_direct=use_direct,
                )
                num_stripes = 1
            logger.info(
                "KunlunNVMeDirectHiCacheStorage ready: namespace=%s stripes=%d "
                "tp_rank=%d is_writer=%s o_direct=%s cap=%.2f GiB read_workers=%d "
                "write_workers=%d dedup_shared_reads=%s",
                self.file_path,
                num_stripes,
                self._tp_rank,
                is_writer,
                self._arena.direct_enabled,
                self._arena._capacity_bytes / (1024**3),
                self.read_workers,
                self.write_workers,
                self._dedup_shared_host_reads,
            )

        def _init_config_suffix(self, storage_config) -> None:
            if getattr(storage_config, "is_mla_model", False) and getattr(
                storage_config, "attn_cp_rank", 0
            ):
                normalized = copy.copy(storage_config)
                normalized.attn_cp_rank = 0
                super()._init_config_suffix(normalized)
            else:
                super()._init_config_suffix(storage_config)

        @staticmethod
        def _shared_host_kv_enabled() -> bool:
            try:
                from sglang_kunlun.hooks.mem_cache import shared_host_kv

                is_enabled = getattr(shared_host_kv, "is_enabled", None)
                if callable(is_enabled):
                    return bool(is_enabled())
                return bool(getattr(shared_host_kv, "ENABLED", False))
            except Exception:
                return False

        @classmethod
        def _namespace_name(cls, storage_config, mem_pool_host) -> str:
            """Share one namespace across MLA CP/TP ranks so TP0 writes are visible to all ranks."""
            storage_rank = 0 if storage_config.is_mla_model else storage_config.tp_rank
            cp_rank = 0 if storage_config.is_mla_model else storage_config.attn_cp_rank
            fields: list[Any] = [
                cls._NAMESPACE_FORMAT_VERSION,
                storage_config.model_name or "",
                storage_rank,
                storage_config.tp_size,
                storage_config.pp_rank,
                storage_config.pp_size,
                cp_rank,
                storage_config.attn_cp_size,
                storage_config.is_mla_model,
                storage_config.tp_lcm_size,
                storage_config.should_split_heads,
            ]
            if mem_pool_host is not None:
                fields.extend(
                    (
                        mem_pool_host.layout,
                        mem_pool_host.page_size,
                        str(mem_pool_host.dtype),
                        mem_pool_host.size_per_token,
                    )
                )
            identity = "\0".join(str(field) for field in fields)
            digest = hashlib.sha256(identity.encode()).hexdigest()[:24]
            return f"namespace-{digest}"

        def _parallel_write_map(self, fn, *iterables) -> list:
            if self._write_executor is None:
                return [fn(*args) for args in zip(*iterables)]
            items = list(zip(*iterables))
            if len(items) <= 1:
                return [fn(*args) for args in items]
            futures = [self._write_executor.submit(fn, *args) for args in items]
            return [f.result() for f in futures]

        def _transfer_pages(
            self,
            pool_name: str,
            host_pool,
            keys: List[str],
            host_indices,
            *,
            read: bool,
        ) -> tuple[List[bool], int, int]:
            page_size = host_pool.page_size
            expected = len(keys) * page_size
            if host_indices is None or host_indices.numel() != expected:
                logger.error(
                    "KunlunNVMeDirect %s indices length mismatch for %s: expected %s, got %s",
                    "read" if read else "write",
                    pool_name,
                    expected,
                    host_indices.numel() if host_indices is not None else 0,
                )
                return [False] * len(keys), 0, 0
            storage_keys = [self._log_key(pool_name, key) for key in keys]
            if self._pool_direct_io[pool_name]:
                page_buffers = self._pool_page_buffers(
                    host_pool, host_indices, len(keys)
                )
                if page_buffers is None:
                    return [False] * len(keys), 0, 0
                if read:
                    results = self._parallel_map(
                        self._read_page_buffers, storage_keys, page_buffers
                    )
                    num_bytes = sum(
                        sum(len(buffer) for buffer in buffers)
                        for ok, buffers in zip(results, page_buffers)
                        if ok
                    )
                    return results, sum(results), num_bytes
                sized = self._parallel_write_map(
                    self._write_page_buffers, storage_keys, page_buffers
                )
            else:
                op = self._staged_read_page if read else self._staged_write_page
                offsets = [host_indices[i * page_size].item() for i in range(len(keys))]
                mapper = self._parallel_map if read else self._parallel_write_map
                sized = mapper(
                    op,
                    [pool_name] * len(keys),
                    keys,
                    [host_pool] * len(keys),
                    offsets,
                )
            results = [ok for ok, _ in sized]
            pages = sum(1 for _, num_bytes in sized if num_bytes)
            return results, pages, sum(num_bytes for _, num_bytes in sized)

        def _batch_io_v2(self, transfers, *, read: bool) -> dict[str, List[bool]]:
            """Flatten multi-pool direct-IO transfers into one parallel dispatch."""
            if len(transfers) <= 1 or not all(
                self._pool_direct_io.get(t.name, False) for t in transfers
            ):
                return super()._batch_io_v2(transfers, read=read)

            import time

            start = time.perf_counter()
            flat_keys: list[str] = []
            flat_bufs: list[list[memoryview]] = []
            slices: list[tuple[str, int, int]] = []
            results: dict[str, List[bool]] = {}
            for transfer in transfers:
                keys = transfer.keys or []
                host_pool = self.registered_pools[transfer.name]
                expected = len(keys) * host_pool.page_size
                if (
                    transfer.host_indices is None
                    or transfer.host_indices.numel() != expected
                ):
                    results[transfer.name] = [False] * len(keys)
                    continue
                page_buffers = self._pool_page_buffers(
                    host_pool, transfer.host_indices, len(keys)
                )
                if page_buffers is None:
                    results[transfer.name] = [False] * len(keys)
                    continue
                begin = len(flat_keys)
                for key, bufs in zip(keys, page_buffers):
                    flat_keys.append(self._log_key(transfer.name, key))
                    flat_bufs.append(bufs)
                slices.append((transfer.name, begin, len(flat_keys)))

            total_bytes = 0
            max_pages = 0
            if flat_keys:
                if read:
                    flat_ok = self._parallel_map(
                        self._read_page_buffers, flat_keys, flat_bufs
                    )
                    for name, b, e in slices:
                        sub_ok = flat_ok[b:e]
                        results[name] = sub_ok
                        max_pages = max(max_pages, sum(sub_ok))
                        total_bytes += sum(
                            sum(len(buf) for buf in bufs)
                            for ok, bufs in zip(sub_ok, flat_bufs[b:e])
                            if ok
                        )
                else:
                    flat_sized = self._parallel_write_map(
                        self._write_page_buffers, flat_keys, flat_bufs
                    )
                    for name, b, e in slices:
                        sub = flat_sized[b:e]
                        results[name] = [ok for ok, _ in sub]
                        max_pages = max(max_pages, sum(1 for _, nb in sub if nb))
                        total_bytes += sum(nb for _, nb in sub)

            self._record_io_metrics(
                prefetch=read,
                pages=max_pages,
                num_bytes=total_bytes,
                elapsed_s=time.perf_counter() - start,
            )
            return results

        def exists(self, key: str) -> bool:
            """Return whether the suffixed key exists in the NVMe arena."""
            suffixed = self._get_suffixed_key(key)
            return self._arena.contains(suffixed)

        def _present_filename(self, filename: str) -> Optional[str]:
            stem = filename[:-4] if filename.endswith(".bin") else filename
            return filename if self._arena.contains(stem) else None

        def _collect_existing_component_keys(
            self,
            keys: List[str],
            pool_transfers=None,
        ) -> set[str]:
            present: set[str] = set()
            for key in keys:
                comp = self._get_component_key(key)
                if self._arena.contains(comp):
                    present.add(f"{comp}.bin")
            for transfer in pool_transfers or []:
                tname = transfer.name
                for key in keys:
                    comp = self._get_component_key(key, tname)
                    if self._arena.contains(comp):
                        present.add(f"{comp}.bin")
            return present

        def _read_page_buffers(self, key: str, buffers: list[memoryview]) -> bool:
            suffixed = self._get_suffixed_key(key)
            if self._dedup_shared_host_reads:
                return self._arena.contains(suffixed)
            return self._arena.read(suffixed, buffers)

        def _write_page_buffers(
            self, key: str, buffers: list[memoryview]
        ) -> tuple[bool, int]:
            suffixed = self._get_suffixed_key(key)
            return self._arena.write(suffixed, buffers)

        def clear(self) -> bool:
            """Clear all pages from the underlying NVMe arena."""
            return self._arena.clear()

        def close(self) -> None:
            """Shut down the write executor and close the underlying arena."""
            if self._write_executor is not None:
                self._write_executor.shutdown(wait=True)
                self._write_executor = None
            self._arena.close()
            super().close()

    return KunlunNVMeDirectHiCacheStorage


KunlunNVMeDirectHiCacheStorage = None
try:
    KunlunNVMeDirectHiCacheStorage = _make_direct_storage_class()
except Exception:
    KunlunNVMeDirectHiCacheStorage = None


def register_nvme_direct_backend() -> None:
    """Register ``kunlun_nvme_direct`` into SGLang's StorageBackendFactory."""
    try:
        from sglang.srt.mem_cache.storage.backend_factory import (
            StorageBackendFactory,
        )
    except Exception:
        return

    if "kunlun_nvme_direct" not in StorageBackendFactory._registry:
        StorageBackendFactory.register_backend(
            "kunlun_nvme_direct",
            "sglang_kunlun.hooks.mem_cache.nvme_direct_store",
            "KunlunNVMeDirectHiCacheStorage",
        )


try:
    from sglang.srt.plugins.hook_registry import HookType, plugin_hook

    @plugin_hook(
        "sglang.srt.mem_cache.storage.backend_factory."
        "StorageBackendFactory._create_builtin_backend",
        type=HookType.AROUND,
    )
    def create_kunlun_nvme_direct_backend(
        original_fn,
        cls,
        backend_name,
        backend_class,
        storage_config,
        mem_pool_host,
    ):
        """Instantiate ``kunlun_nvme_direct`` with ``(storage_config, mem_pool_host)``."""
        if backend_name == "kunlun_nvme_direct":
            return backend_class(storage_config, mem_pool_host)
        return original_fn(
            cls, backend_name, backend_class, storage_config, mem_pool_host
        )

except Exception:
    pass
