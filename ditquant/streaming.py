"""Streaming Safetensors I/O with bounded RAM and cold page-cache eviction.

Provides two building blocks tailored for 16 GB VRAM / 32 GB RAM machines:
- `ColdSafetensorsReader`: reads individual tensors by offset without `mmap()`,
  evicts read pages via `POSIX_FADV_DONTNEED`, and streams directly to CUDA
  via `comfy_aimdo.host_buffer.read_file_to_device(..., mark_cold=True)` (when
  initialized) or a single reusable pinned staging buffer.
- `StreamingSafetensorsWriter`: streams tensors straight to a temporary file
  behind a pre-reserved padded header slot (with an optional bounded background
  writer thread) and atomically renames it into place on `finalize()`, keeping
  output-checkpoint Host RAM near zero instead of buffering the entire model.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import queue
import struct
import threading
from pathlib import Path

import torch

DTYPE_TO_TAG: dict[torch.dtype, str] = {
    torch.float64: "F64",
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
}
if hasattr(torch, "float8_e4m3fn"):
    DTYPE_TO_TAG[torch.float8_e4m3fn] = "F8_E4M3"
if hasattr(torch, "float8_e5m2"):
    DTYPE_TO_TAG[torch.float8_e5m2] = "F8_E5M2"

TAG_TO_DTYPE: dict[str, torch.dtype] = {tag: dt for dt, tag in DTYPE_TO_TAG.items()}

_HAS_FADVISE = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")
_PAGE_SIZE = 4096
_WRITE_CHUNK = 64 << 20
_MAX_PINNED_STAGE = 256 << 20
_AIMDO_READER_DISABLED = False


def _fadvise_dontneed(fd: int, offset: int, length: int) -> None:
    if not _HAS_FADVISE or fd < 0:
        return
    try:
        os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass


def _evict_tensor_range(fd: int, abs_offset: int, nbytes: int) -> None:
    """Advise the OS to drop completed pages for `[abs_offset, abs_offset + nbytes)`.

    Aligns the start down and the end down to page boundaries so the current
    tensor's pages (and any trailing boundary page from the previous tensor) are
    reclaimed without prematurely evicting the first partial page of the next
    tensor during sequential scans.
    """
    if not _HAS_FADVISE or nbytes <= 0:
        return
    start = abs_offset & ~(_PAGE_SIZE - 1)
    end = (abs_offset + nbytes) & ~(_PAGE_SIZE - 1)
    if end > start:
        _fadvise_dontneed(fd, start, end - start)


def _aimdo_host_buffer():
    """Return `comfy_aimdo.host_buffer` iff aimdo is initialized and healthy on CUDA."""
    if _AIMDO_READER_DISABLED:
        return None
    try:
        import comfy_aimdo.control as control
        import comfy_aimdo.host_buffer as hb
    except Exception:
        return None
    if getattr(control, "lib", None) is None or not getattr(control, "devctxs", None):
        return None
    if getattr(hb, "lib", None) is None or not hasattr(hb, "read_file_to_device"):
        return None
    return hb


def _read_exact(f, offset: int, dst_ptr: int, nbytes: int) -> None:
    if nbytes == 0:
        return
    buf = (ctypes.c_ubyte * nbytes).from_address(dst_ptr)
    view = memoryview(buf)
    try:
        f.seek(offset)
        done = 0
        while done < nbytes:
            n = f.readinto(view[done:])
            if not n:
                raise EOFError(f"unexpected EOF reading {nbytes} bytes at offset {offset}")
            done += n
    finally:
        view.release()


def _write_exact(f, src_ptr: int, nbytes: int) -> None:
    if nbytes == 0:
        return
    buf = (ctypes.c_ubyte * nbytes).from_address(src_ptr)
    view = memoryview(buf)
    try:
        sent = 0
        while sent < nbytes:
            end = min(nbytes, sent + _WRITE_CHUNK)
            n = f.write(view[sent:end])
            if not n:
                raise OSError("short write (0 bytes written)")
            sent += n
    finally:
        view.release()


class ColdSafetensorsReader:
    """Offset-based Safetensors reader without `mmap()` or page-cache bloat."""

    def __init__(self, path: str | Path, *, evict: bool = True, compute_sha: bool = False):
        self.path = Path(path)
        self._evict = evict
        self._lock = threading.Lock()
        self._f = open(self.path, "rb", buffering=0)
        try:
            self._fd = self._f.fileno()
            if _HAS_FADVISE and hasattr(os, "POSIX_FADV_SEQUENTIAL"):
                try:
                    os.posix_fadvise(self._fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
                except OSError:
                    pass
            self._file_size = os.fstat(self._fd).st_size
            raw_len = self._f.read(8)
            if len(raw_len) != 8:
                raise ValueError(f"{self.path}: truncated safetensors header")
            (header_len,) = struct.unpack("<Q", raw_len)
            raw_hdr = self._f.read(header_len)
            if len(raw_hdr) != header_len:
                raise ValueError(f"{self.path}: truncated safetensors metadata")
            header = json.loads(raw_hdr.decode("utf-8"))
        except Exception:
            self._f.close()
            raise

        self._data_start = 8 + header_len
        self._hasher = hashlib.sha256() if compute_sha else None
        self._hash_pos = 0
        if self._hasher is not None:
            self._hasher.update(raw_len)
            self._hasher.update(raw_hdr)
            self._hash_pos = self._data_start
        raw_meta = header.pop("__metadata__", None)
        self.meta: dict[str, str] = dict(raw_meta) if isinstance(raw_meta, dict) else {}
        self._entries: dict[str, tuple[torch.dtype, tuple[int, ...], int, int]] = {}
        for key, info in header.items():
            tag = info["dtype"]
            if tag not in TAG_TO_DTYPE:
                raise ValueError(f"{self.path}: unsupported safetensors dtype {tag!r} for {key!r}")
            dt = TAG_TO_DTYPE[tag]
            shape = tuple(int(d) for d in info["shape"])
            start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            self._entries[key] = (dt, shape, start, end - start)
        self.keys: list[str] = list(self._entries.keys())
        self._keys_by_offset: list[str] = sorted(self._entries, key=lambda k: self._entries[k][2])
        self._stage: torch.Tensor | None = None
        self._stage_event: torch.cuda.Event | None = None
        self._closed = False

    def _feed_hash(self, abs_off: int, ptr: int, nbytes: int) -> None:
        if self._hasher is None or nbytes == 0:
            return
        if abs_off == self._hash_pos:
            buf = (ctypes.c_ubyte * nbytes).from_address(ptr)
            mv = memoryview(buf)
            try:
                self._hasher.update(mv)
            finally:
                mv.release()
            self._hash_pos += nbytes
        else:
            # Non-contiguous scan: abandon pass-through hash; provenance falls back cleanly.
            self._hasher = None

    def sha16_if_complete(self) -> str | None:
        """Return 16-hex-char SHA-256 iff every byte of the file was hashed in order."""
        if self._hasher is not None and self._hash_pos == self._file_size:
            return self._hasher.hexdigest()[:16]
        return None

    def keys_in_file_order(self) -> list[str]:
        """Keys sorted by ascending byte offset for sequential NVMe I/O."""
        return list(self._keys_by_offset)

    def __contains__(self, key: str) -> bool:
        return key in self._entries

    def shape(self, key: str) -> tuple[int, ...]:
        return self._entries[key][1]

    def dtype(self, key: str) -> torch.dtype:
        return self._entries[key][0]

    def nbytes(self, key: str) -> int:
        return self._entries[key][3]

    def get_tensor(self, key: str, *, evict: bool | None = None) -> torch.Tensor:
        dt, shape, rel_off, nbytes = self._entries[key]
        out = torch.empty(shape, dtype=dt)
        if nbytes == 0:
            return out
        abs_off = self._data_start + rel_off
        do_evict = self._evict if evict is None else evict
        with self._lock:
            _read_exact(self._f, abs_off, out.data_ptr(), nbytes)
            self._feed_hash(abs_off, out.data_ptr(), nbytes)
            if do_evict:
                _evict_tensor_range(self._fd, abs_off, nbytes)
        return out

    def get_tensor_on_device(
        self, key: str, device: torch.device | str, *, evict: bool | None = None
    ) -> torch.Tensor:
        dev = torch.device(device)
        if dev.type != "cuda":
            return self.get_tensor(key, evict=evict).to(dev)
        dt, shape, rel_off, nbytes = self._entries[key]
        dst = torch.empty(shape, dtype=dt, device=dev)
        if nbytes == 0:
            return dst
        abs_off = self._data_start + rel_off
        do_evict = self._evict if evict is None else evict

        # Fast path 1: comfy-aimdo direct Disk -> GPU transfer with mark_cold.
        # (Skip when pass-through SHA is active; fall back cleanly if aimdo's
        # signature changes in a future release.)
        hb = None if self._hasher is not None else _aimdo_host_buffer()
        if hb is not None:
            global _AIMDO_READER_DISABLED
            stream = torch.cuda.current_stream(dev)
            try:
                with self._lock:
                    hb.read_file_to_device(
                        self._f,
                        abs_off,
                        nbytes,
                        stream.cuda_stream,
                        dst.data_ptr(),
                        dev.index if dev.index is not None else 0,
                        mark_cold=do_evict,
                    )
                return dst
            except (AttributeError, TypeError, RuntimeError):
                with self._lock:
                    _AIMDO_READER_DISABLED = True

        # Fast path 2: reusable pinned staging buffer -> async H2D DMA + page eviction.
        if nbytes <= _MAX_PINNED_STAGE:
            with self._lock:
                if self._stage_event is not None:
                    self._stage_event.synchronize()
                if self._stage is None or self._stage.numel() < nbytes:
                    self._stage = None
                    alloc = ((nbytes + _PAGE_SIZE - 1) // _PAGE_SIZE) * _PAGE_SIZE
                    self._stage = torch.empty(alloc, dtype=torch.uint8, pin_memory=True)
                _read_exact(self._f, abs_off, self._stage.data_ptr(), nbytes)
                if do_evict:
                    _evict_tensor_range(self._fd, abs_off, nbytes)
                # Hash host staging buffer before launching async H2D DMA.
                self._feed_hash(abs_off, self._stage.data_ptr(), nbytes)
                view = self._stage[:nbytes].view(dt).reshape(shape)
                dst.copy_(view, non_blocking=True)
                if self._stage_event is None:
                    self._stage_event = torch.cuda.Event()
                self._stage_event.record(torch.cuda.current_stream(dev))
            return dst

        # Large tensor fallback (>256 MiB): ephemeral CPU buffer + cold eviction.
        cpu_t = self.get_tensor(key, evict=do_evict)
        dst.copy_(cpu_t, non_blocking=False)
        del cpu_t
        return dst

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        digest = self.sha16_if_complete()
        if digest is not None:
            from .provenance import register_sha16

            register_sha16(self.path, digest)
        with self._lock:
            if self._stage_event is not None:
                try:
                    self._stage_event.synchronize()
                except Exception:
                    pass
                self._stage_event = None
            self._stage = None
            if self._evict:
                _fadvise_dontneed(self._fd, 0, 0)
            self._f.close()

    def __enter__(self) -> ColdSafetensorsReader:
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class StreamingSafetensorsWriter:
    """Streams tensors straight to disk behind a pre-reserved padded JSON header."""

    def __init__(
        self,
        dst: str | Path,
        *,
        expected_tensors: int = 256,
        reserve_bytes: int | None = None,
        extra_header_bytes: int = 0,
        async_write: bool = True,
    ):
        self.dst = Path(dst)
        self.dst.parent.mkdir(parents=True, exist_ok=True)
        tid = threading.get_ident()
        self._tmp = self.dst.with_name(f"{self.dst.name}.tmp.{os.getpid()}.{tid}")

        if reserve_bytes is None:
            raw_est = max(65536, int(expected_tensors) * 512) + max(0, int(extra_header_bytes))
            reserve_bytes = ((raw_est + _PAGE_SIZE - 1) // _PAGE_SIZE) * _PAGE_SIZE
        else:
            reserve_bytes = max(8, ((int(reserve_bytes) + 7) // 8) * 8)
        self._reserve = reserve_bytes
        self._data_start = 8 + self._reserve
        self._offset = 0
        self._entries: dict[str, dict] = {}
        self._closed = False
        self._finalized = False

        self._f = open(self._tmp, "w+b", buffering=0)
        try:
            self._fd = self._f.fileno()
            self._f.seek(self._data_start)
        except Exception:
            self._f.close()
            self._tmp.unlink(missing_ok=True)
            raise

        self._error: BaseException | None = None
        self._queue: queue.Queue[tuple[str, torch.Tensor] | None] | None = None
        self._worker: threading.Thread | None = None
        if async_write:
            self._queue = queue.Queue(maxsize=2)
            self._worker = threading.Thread(target=self._run_worker, daemon=True)
            self._worker.start()

    def _run_worker(self) -> None:
        assert self._queue is not None
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                return
            try:
                if self._error is not None:
                    continue
                _key, tensor = item
                nbytes = tensor.numel() * tensor.element_size()
                _write_exact(self._f, tensor.data_ptr(), nbytes)
                del tensor
            except BaseException as exc:
                if self._error is None:
                    self._error = exc
            finally:
                self._queue.task_done()

    def _check_error(self) -> None:
        if self._error is not None:
            raise self._error

    def write_tensor(self, key: str, tensor: torch.Tensor) -> None:
        """Stream `tensor` to the temporary file and record its header entry."""
        self._check_error()
        if self._closed:
            raise RuntimeError("StreamingSafetensorsWriter is already closed")
        if key in self._entries:
            raise ValueError(f"duplicate tensor key {key!r}")
        cpu_t = tensor.detach().to("cpu").contiguous()
        dt = cpu_t.dtype
        if dt not in DTYPE_TO_TAG:
            raise ValueError(f"unsupported safetensors dtype {dt} for {key!r}")
        nbytes = cpu_t.numel() * cpu_t.element_size()
        start = self._offset
        end = start + nbytes
        self._offset = end
        self._entries[key] = {
            "dtype": DTYPE_TO_TAG[dt],
            "shape": list(cpu_t.shape),
            "data_offsets": [start, end],
        }
        if self._queue is not None:
            self._queue.put((key, cpu_t))
        else:
            _write_exact(self._f, cpu_t.data_ptr(), nbytes)
            del cpu_t

    def _join_worker(self) -> None:
        if self._queue is not None and self._worker is not None:
            self._queue.put(None)
            self._worker.join()
            self._worker = None
            self._queue = None

    def finalize(self, dst: str | Path | None = None, metadata: dict[str, str] | None = None) -> None:
        """Write the Safetensors JSON header and atomically rename to `dst`."""
        target = Path(dst) if dst is not None else self.dst
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._join_worker()
            self._check_error()

            header: dict[str, object] = {}
            if metadata:
                header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
            for k in sorted(self._entries):
                header[k] = self._entries[k]
            raw_hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")

            if len(raw_hdr) <= self._reserve:
                # Fast O(1) path: pad JSON with trailing ASCII spaces inside reserved slot.
                padded = raw_hdr + b" " * (self._reserve - len(raw_hdr))
                self._f.seek(0)
                self._f.write(struct.pack("<Q", self._reserve))
                self._f.write(padded)
                self._f.flush()
                self._f.close()
                self._closed = True
                os.replace(self._tmp, target)
            else:
                # Overflow fallback: exact header + streaming 16 MiB payload copy.
                pad = (-len(raw_hdr)) % 8
                padded = raw_hdr + b" " * pad
                alt = target.with_name(f"{target.name}.rewrite.{os.getpid()}.{threading.get_ident()}")
                try:
                    with open(alt, "wb", buffering=0) as out_f:
                        out_f.write(struct.pack("<Q", len(padded)))
                        out_f.write(padded)
                        self._f.seek(self._data_start)
                        remaining = self._offset
                        buf = bytearray(min(16 << 20, max(4096, remaining)))
                        mv = memoryview(buf)
                        while remaining > 0:
                            want = min(len(buf), remaining)
                            n = self._f.readinto(mv[:want])
                            if not n:
                                raise EOFError("unexpected EOF copying streaming safetensors payload")
                            out_f.write(mv[:n])
                            remaining -= n
                        out_f.flush()
                    self._f.close()
                    self._closed = True
                    os.replace(alt, target)
                finally:
                    alt.unlink(missing_ok=True)
                    self._tmp.unlink(missing_ok=True)
            self._finalized = True
        except BaseException:
            self.abort()
            raise

    def abort(self) -> None:
        """Cleanly cancel background writing and delete any temporary file."""
        if self._finalized:
            return
        try:
            self._join_worker()
        except Exception:
            pass
        if not self._closed:
            self._closed = True
            try:
                self._f.close()
            except Exception:
                pass
        self._tmp.unlink(missing_ok=True)

    def __enter__(self) -> StreamingSafetensorsWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if not self._finalized:
            self.abort()
        return False
